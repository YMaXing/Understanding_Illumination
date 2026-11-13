#!/usr/bin/env python3
"""Study 1e: per-image material tolerance (contained, descriptive what-if; nothing frozen), plus two follow-ups.
Development data: dev v2 + the 15. Existing code and packages only.

    illumination_edge/run.sh study1e.py compute [--workers 6]   # tolerance arms -> outputs/study1e/data.json
    illumination_edge/run.sh study1e.py report                  # -> walkthrough/study1e/report.md
    illumination_edge/run.sh study1e.py auc                     # item 4 -> walkthrough/study1e/z_auc.md
    illumination_edge/run.sh study1e.py power                   # item 5 -> walkthrough/study1e/power_density.md

Tolerance. Calibrated once from the FROZEN detector's extended-continuation contours (study1d.calibrate on step -
material contours; no feedback loop; pooled fallback for < 3 contours): spread_img = sigma_ISD (noise removed, deg).
alpha_img = tan(k spread_img), k in {1, 1.5}, clipped to [0.04, 0.09]. material_edges' in-plane tolerance alpha
(frozen 0.06; D_mu = max(dmu - alpha |dpar|, 0) / ...) is set per image. Arms per k:
  loosen   alpha = max(alpha_img, 0.06)     tighten  alpha = min(alpha_img, 0.06)     both  alpha = alpha_img
Masks: SM_alpha = raw step & ~(distance to material_edges.detect(alpha) <= 2); H29_alpha = the same with H29 material
edges built at alpha (candidates_v2.material_h29 with alpha in both the fine strength and the detector; identical at
0.06). V2 on H29_alpha: contour features recomputed on the new mask (continuation veto against the frozen material
edges), z with the frozen calibration (study1d V2), (t, w) = the per-image out-of-fold choice of H29 + V2 (study1d), so
only the tolerance changes. Weight form as the validation metric; class transitions on the centre rule.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import distance_transform_edt

import common as C
import walkthrough as W
import study1b_cues as S1
import study1c as S1C
import study1d as S1D

HERE = Path(__file__).resolve().parent
OUT = C.OUT / "study1e"
DOC = HERE / "walkthrough" / "study1e"
KS = (1.0, 1.5)
A0 = 0.06


def material_h29_alpha(img, isd, alpha):
    ME = C.ME
    noise = ME.estimate_noise(img)
    fine = ME.boundary_strength(img, isd, 4.0, 8, alpha, 0.03, guard=1.5, noise=noise)
    r = ME.detect(img, isd, alpha=alpha)
    support = cv2.dilate(r["coarse_edges"].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    S, T = fine["strength"], fine["theta"]
    H, Wd = S.shape
    rr, cc = np.mgrid[0:H, 0:Wd].astype(np.float32)
    dy, dx = np.sin(T), np.cos(T)
    a = ndi.map_coordinates(S, [rr + dy, cc + dx], order=1, mode="nearest")
    b = ndi.map_coordinates(S, [rr - dy, cc - dx], order=1, mode="nearest")
    fcand = (S * ((S >= a) & (S >= b))) > 2.0
    f16 = r["fine_strength"].astype(np.float16).astype(np.float32)
    pre = fcand & (support | (f16 >= 8.0))
    lab, n = ndi.label(pre, structure=np.ones((3, 3)))
    ln = np.bincount(lab.ravel(), minlength=n + 1)
    ln[0] = 0
    return pre & (ln >= 10)[lab], r["edges"].astype(bool)


def build_ctx(img, isd_raw, raw, mat):
    import importance as IM
    I = img.astype(np.float64)
    H, Wd = img.shape[:2]
    lp = C.log_rgb(img).astype(np.float64)
    isd = C.unit(isd_raw.astype(np.float64))
    noise = C.ME.estimate_noise(img)
    L2 = IM.smooth(IM.lum(img), 2.0).astype(np.float64)
    gy, gx = np.gradient(L2)
    theta = np.arctan2(gy, gx)
    gmag = np.hypot(gy, gx) + 1e-12
    ny, nx = gy / gmag, gx / gmag
    rr, cc = np.nonzero(raw)
    side = {}
    for sgn in (1, -1):
        acc = 0
        for d in (2, 3, 4, 5):
            acc = acc + np.stack([ndi.map_coordinates(lp[..., k], [rr + sgn * d * ny[rr, cc], cc + sgn * d * nx[rr, cc]], order=1, mode="nearest") for k in range(3)], 1)
        side[sgn] = acc / 4
    sidev = np.full((H, Wd, 3), np.nan)
    sidev[rr, cc] = side[1] - side[-1]
    step = np.full((H, Wd), np.nan)
    step[rr, cc] = np.abs(((side[1] - side[-1]) * isd[rr, cc]).sum(1))
    con = np.abs(ndi.map_coordinates(L2, [rr + 3 * ny[rr, cc], cc + 3 * nx[rr, cc]], order=1, mode="nearest") -
                 ndi.map_coordinates(L2, [rr - 3 * ny[rr, cc], cc - 3 * nx[rr, cc]], order=1, mode="nearest"))
    strong = np.zeros((H, Wd), bool)
    strong[rr[con >= np.log(1.25)], cc[con >= np.log(1.25)]] = True
    junc = np.zeros((H, Wd), bool)
    for dr in range(-2, 3):
        for dc in range(-2, 3):
            if dr == 0 and dc == 0:
                continue
            sh_s = np.zeros((H, Wd), bool)
            sh_t = np.zeros((H, Wd))
            ys, yd = slice(max(dr, 0), H + min(dr, 0)), slice(max(-dr, 0), H + min(-dr, 0))
            xs, xd = slice(max(dc, 0), Wd + min(dc, 0)), slice(max(-dc, 0), Wd + min(-dc, 0))
            sh_s[yd, xd] = strong[ys, xs]
            sh_t[yd, xd] = theta[ys, xs]
            junc |= raw & sh_s & (S1C.angdiff(sh_t, theta) >= np.radians(30))
    return dict(raw=raw, mat=mat, matd=C.dist_to(mat), step=step, theta=theta, strong=strong, sidev=sidev, isd=isd,
                lab_cache={}, junc=junc, cont_cache={})


def _one(job):
    cv2.setNumThreads(1)
    import candidates_v2 as CV
    import major_edges as MJ
    import pairs_score as PS
    import validation as V
    setname, stem, cfg, recs, alphas = job
    img = C.load_rgb(cfg["img"][stem])
    isd_raw = cv2.imread(str(cfg["isd"][stem]), cv2.IMREAD_UNCHANGED)
    raw = np.load(cfg["raw"] / f"{stem}.npz")["illum"].astype(bool)
    mat0 = np.load(cfg["det"] / f"{stem}.npz")["material"].astype(bool)
    gw = np.load(cfg["geom"] / f"{stem}.npz")["w"].astype(np.float32)
    ctx = build_ctx(img, isd_raw, raw, mat0)
    pairs = {q["t"]: q for q in cfg["pairs"] if q["image"] == stem}
    out = {}
    for a in sorted(set(alphas)):
        if abs(a - A0) < 1e-9:
            continue
        m2a, m0a = material_h29_alpha(img, isd_raw, a)
        res = {}
        for name, mat, base0 in (("SM", m0a, mat0), ("H29", m2a, None)):
            mask = raw & ~(C.dist_to(mat) <= 2)
            wi = CV.w_illum(mask, 2.0, 1.0)
            lab = ndi.label(mask, structure=np.ones((3, 3)))[0]
            lg = MJ.long_only(mask, 16)
            _, (ir, ic) = distance_transform_edt(~mask, return_indices=True)
            cid, nl = lab[ir, ic], lg[ir, ic]
            zones, hits, used = {}, {}, set()
            for r in recs:
                q = pairs[r["t"]]
                zr, zc, _, _ = V.band(q, mask.shape, r["edge_pos"])
                zones[r["t"]] = dict(wi=wi[zr, zc].astype(float).tolist(), cid=cid[zr, zc].tolist(), nl=nl[zr, zc].tolist(), gh=(gw[zr, zc] >= 0.5).tolist())
                hits[r["t"]] = bool(PS.near_segment(q, mask))
                used |= set(int(k) for k, w_ in zip(cid[zr, zc], wi[zr, zc]) if w_ < 0.5)
            feats = {}
            if name == "H29":
                ctx["lab_cache"] = {}
                f_, _ = S1C.contour_features(mask, sorted(used), ctx)
                feats = {str(k): v for k, v in f_.items()}
            res[name] = dict(zones=zones, feats=feats, hits=hits, mat_px=int(mat.sum()))
        res["blast"] = dict(sm_added=int((m0a & ~mat0).sum()), sm_removed=int((mat0 & ~m0a).sum()), sm_frozen=int(mat0.sum()))
        out[f"{a:.6f}"] = res
    hits0 = {}
    il0 = np.load(cfg["det"] / f"{stem}.npz")["illum"].astype(bool)
    for r in recs:
        hits0[r["t"]] = bool(PS.near_segment(pairs[r["t"]], il0))
    return setname, stem, dict(by_alpha=out, hits_frozen=hits0)


def alphas_for(cal):
    out = {}
    for key, c in cal.items():
        s = c["sigma"]
        out[key] = {k: float(np.clip(np.tan(k * s), 0.04, 0.09)) for k in KS}
    return out


def arm_alpha(a_img, arm):
    return max(a_img, A0) if arm == "loosen" else min(a_img, A0) if arm == "tighten" else a_img


def cmd_compute(a):
    OUT.mkdir(parents=True, exist_ok=True)
    Z = json.loads((C.OUT / "study1c" / "data.json").read_text())
    cal, _ = S1D.calibrate(Z)
    AL = alphas_for(cal)
    jobs = []
    for setname in ("dev", "heldout"):
        cfg = W.set_config(setname)
        D = json.loads(S1.DESC[setname].read_text())["recs"]
        for s in cfg["stems"]:
            key = f"{setname}|{s}"
            al = [arm_alpha(AL[key][k], arm) for k in KS for arm in ("loosen", "tighten", "both")]
            jobs.append((setname, s, cfg, [r for r in D if r["image"] == s], al))
    with ProcessPoolExecutor(a.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        res = list(ex.map(_one, jobs))
    (OUT / "data.json").write_text(json.dumps(dict(images={f"{s}|{st}": d for s, st, d in res}, alphas=AL,
                                                    cal={k: {kk: vv for kk, vv in c.items() if kk != "A"} for k, c in cal.items()}), default=float))
    print("images", len(res))


def cmd_report(a):
    DOC.mkdir(parents=True, exist_ok=True)
    Z = json.loads((C.OUT / "study1c" / "data.json").read_text())
    E = json.loads((OUT / "data.json").read_text())
    B = json.loads((C.OUT / "study1d" / "best.json").read_text())
    assert B["best"] == "V2"
    cal = B["cal"]
    Zd, desc, keys, by_img = S1D.load()
    base = {b: {} for b in ("SM", "H29")}
    for k in keys:
        for b in ("SM", "H29"):
            base[b].update(S1D.cells_for(Z[k], b, {}, None))
    ref_v2 = B["cells"]                                      # H29 + V2 (out-of-fold)
    AL = E["alphas"]
    arms = [(k, arm) for k in KS for arm in ("loosen", "tighten", "both")]

    def cells_arm(k, arm):
        sm, h29v2, hits = {}, {}, {}
        for key in keys:
            a_ = arm_alpha(AL[key][str(k)], arm)
            ak = f"{a_:.6f}"
            img = E["images"][key]
            if abs(a_ - A0) < 1e-9:
                for t in Z[key]["arms"]["SM"]["zones"]:
                    sm[t] = base["SM"][t]
                    h29v2[t] = ref_v2[t]
                    hits[t] = img["hits_frozen"][t]
                continue
            d = img["by_alpha"][ak]
            dd = dict(arms=dict(SM=dict(zones=d["SM"]["zones"], feats={}), H29=dict(zones=d["H29"]["zones"], feats=d["H29"]["feats"])))
            sm.update(S1D.cells_for(dd, "SM", {}, None))
            zmap = {cid: S1D.z_variant(f, cal[key], "V2") for cid, f in d["H29"]["feats"].items()}
            t_, w_ = B["chosen"][key]
            h29v2.update(S1D.cells_for(dd, "H29", zmap, dict(t=t_, w=w_)))
            hits.update(d["SM"]["hits"])
        return sm, h29v2, hits

    scopes = (("pooled", keys), ("pooled without 084", [k for k in keys if not k.endswith("taiwei_cui_084")]), ("084", [k for k in keys if k.endswith("taiwei_cui_084")]))
    L = ["# Study 1e: per-image material tolerance (development data; descriptive what-if; nothing frozen)", "",
         "Definitions: `study1e.py` docstring. Weight form (all pairs) for D; centre rule for class transitions.", "",
         "## alpha per image (frozen 0.06)", "", "| image | σ_ISD (°) | source | alpha k = 1 | alpha k = 1.5 |", "|---|---|---|---|---|"]
    for key in keys:
        L.append(f"| {key.split('|')[1]} | {np.degrees(cal[key]['sigma']):.2f} | {cal[key]['src']} | {AL[key]['1.0']:.3f} | {AL[key]['1.5']:.3f} |")
    L += ["", "## Blast radius: frozen material-edge pixels added / removed (SM detector at the image's alpha)", "",
          "| arm | images changed | px added | px removed | frozen material px | largest change (image: added / removed) |", "|---|---|---|---|---|---|"]
    for k, arm in arms:
        ch, ad, rm, tot, big = 0, 0, 0, 0, (None, 0, 0)
        for key in keys:
            a_ = arm_alpha(AL[key][str(k)], arm)
            img = E["images"][key]
            if abs(a_ - A0) < 1e-9:
                continue
            bl = img["by_alpha"][f"{a_:.6f}"]["blast"]
            ch += 1
            ad += bl["sm_added"]
            rm += bl["sm_removed"]
            tot += bl["sm_frozen"]
            if bl["sm_added"] + bl["sm_removed"] > big[1] + big[2]:
                big = (key.split("|")[1], bl["sm_added"], bl["sm_removed"])
        L.append(f"| k {k}, {arm} | {ch} | {ad} | {rm} | {tot} | {big[0]}: {big[1]} / {big[2]} |")
    L += ["", "## Class transitions (centre rule, SM_alpha vs frozen step − material)", "",
          "| arm | recall misses recovered (by frozen class) | i+b newly missed | precision confusions fixed (by frozen class) | m newly confused |", "|---|---|---|---|---|"]
    from collections import Counter
    D_ = {}
    for k, arm in arms:
        sm, h29v2, hits = cells_arm(k, arm)
        D_[(k, arm)] = (sm, h29v2, hits)
        rec, newm, fix, newc = Counter(), 0, Counter(), 0
        for key in keys:
            h0 = E["images"][key]["hits_frozen"]
            for r in by_img[key]:
                t, d = r["t"], desc[r["t"]]
                if r["type"] != "m":
                    if not h0[t] and hits[t]:
                        rec[d.get("class") or "?"] += 1
                    if h0[t] and not hits[t]:
                        newm += 1
                else:
                    if h0[t] and not hits[t]:
                        fix[d.get("class") if d.get("failure") else "called, not classified"] += 1
                    if not h0[t] and hits[t]:
                        newc += 1
        L.append(f"| k {k}, {arm} | {sum(rec.values())}: " + ", ".join(f"{a_} {b_}" for a_, b_ in rec.most_common()) + f" | {newm} | {sum(fix.values())}: " +
                 ", ".join(f"{a_} {b_}" for a_, b_ in fix.most_common()) + f" | {newc} |")
    L += ["", "## Decision statistics (weight form; D(λ) [CI]; 084 alone: point values only)", "",
          "| arm | comparison | scope | Δrecall | Δconf_long | D(0.25) | D(0.5) |", "|---|---|---|---|---|---|---|"]
    fm = lambda t: f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]{' ✓' if t[1] > 0 else ''}"
    for k, arm in arms:
        sm, h29v2, _ = D_[(k, arm)]
        for nm, ca, cr in (("SM_alpha vs SM", sm, base["SM"]), ("H29_alpha + V2 vs SM", h29v2, base["SM"]), ("H29_alpha + V2 vs H29 + V2", h29v2, ref_v2)):
            for sc, ks in scopes:
                R = [r for x in ks for r in by_img[x]]
                o = S1C.stats(R, ca, cr, ks, reps=2000 if len(ks) > 1 else 1)
                d25 = fm(o[0.25]) if len(ks) > 1 else f"{o[0.25][0]:+.4f}"
                d5 = fm(o[0.5]) if len(ks) > 1 else f"{o[0.5][0]:+.4f}"
                L.append(f"| k {k}, {arm} | {nm} | {sc} | {o['dr']:+.4f} | {o['dc']:+.4f} | {d25} | {d5} |")
    L += ["", "## Recall by |dpar| bin, R-ISD recovered, confusion and harm by class (SM_alpha vs SM; weight form)", "",
          "| arm | scope | " + " | ".join(f"\\|dpar\\| {lo}–{hi if hi < 99 else '∞'}: Δ relaxed" for lo, hi in S1.DBINS) + " | R-ISD recovered (centre / weight) | weight harm (all m) | harm by class: fixed / new |",
          "|---|---|" + "---|" * len(S1.DBINS) + "---|---|---|"]
    for k, arm in arms:
        sm, _, hits = D_[(k, arm)]
        for sc, ks in scopes[:2] + scopes[2:]:
            R = [r for x in ks for r in by_img[x]]
            IB = [r for r in R if r["type"] != "m"]
            bins = []
            for lo, hi in S1.DBINS:
                Y = [r for r in IB if np.isfinite(desc[r["t"]]["dpar"]) and lo <= abs(desc[r["t"]]["dpar"]) < hi]
                wy = max(sum(r["w4"] for r in Y), 1e-12)
                bins.append(sum(r["w4"] * (int(sm[r["t"]]["wrel"]) - int(base["SM"][r["t"]]["wrel"])) for r in Y) / wy)
            RI = [r for r in IB if desc[r["t"]].get("failure") == "recall" and desc[r["t"]].get("class") == "R-ISD"]
            h0 = {r["t"]: E["images"][r["image"]]["hits_frozen"][r["t"]] for r in RI}
            ri = f"{sum(hits[r['t']] and not h0[r['t']] for r in RI)} / {sum(sm[r['t']]['wrel'] and not base['SM'][r['t']]['wrel'] for r in RI)} of {len(RI)}"
            M_ = [r for r in R if r["type"] == "m"]
            wm = max(sum(r["w4"] for r in M_), 1e-12)
            hb = sum(r["w4"] for r in M_ if base["SM"][r["t"]]["harm"]) / wm
            ha = sum(r["w4"] for r in M_ if sm[r["t"]]["harm"]) / wm
            byc = Counter()
            for r in M_:
                c_ = desc[r["t"]].get("class") if desc[r["t"]].get("failure") else "not a frozen confusion"
                if base["SM"][r["t"]]["harm"] and not sm[r["t"]]["harm"]:
                    byc[(c_, "fixed")] += 1
                if sm[r["t"]]["harm"] and not base["SM"][r["t"]]["harm"]:
                    byc[(c_, "new")] += 1
            L.append(f"| k {k}, {arm} | {sc} | " + " | ".join(f"{x:+.3f}" for x in bins) + f" | {ri} | {hb:.3f} → {ha:.3f} | " +
                     ("; ".join(f"{c} {byc[(c, 'fixed')]} / {byc[(c, 'new')]}" for c in sorted({c for c, _ in byc})) or "none") + " |")
    rd = DOC / "report.reading.md"
    if rd.exists():
        L += ["", rd.read_text().rstrip()]
    (DOC / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def cmd_auc(a):
    """Item 4: Study 1b's pair-level z with the per-image sigma_ISD. The Study-1b sigma_p mixes patch noise and the
    1.8 deg ISD error applied in a random tangent direction (in-plane share of its variance: 1/2); noise-only variance =
    max(sigma_p^2 - (1.8 deg)^2 / (2 theta^2), 0); new sigma_p = sqrt(noise var + (sigma_ISD,img / theta)^2)."""
    DOC.mkdir(parents=True, exist_ok=True)
    B = json.loads((C.OUT / "study1d" / "best.json").read_text())
    cal = B["cal"]
    E = json.loads((C.OUT / "study1b" / "cues.json").read_text())["pairs"]
    for e in E:
        key = f"{e['set']}|{e['image']}"
        th = np.radians(e["angle_neutral"])
        if e["p"] is None or th <= 0:
            e["z2"] = None
            continue
        nv = max(e["sigma_p"] ** 2 - (np.radians(1.8) ** 2) / (2 * th ** 2), 0)
        e["z2"] = (e["p"] - 0.5) / np.sqrt(nv + (cal[key]["sigma"] / th) ** 2)
    L = ["# Study 1b's z with the per-image σ_ISD (pair level; descriptive)", "", "Method: `study1e.py auc` docstring (approximation flagged).", "",
         "| cue | " + " | ".join(f"{sc}: with WEAK | {sc}: without WEAK" for sc, _ in S1.SCOPES) + " |", "|---|" + "---|" * 6]
    for nm, f in (("z (Study 1b, constant 1.8°)", lambda e: e["z"]), ("z with per-image σ_ISD", lambda e: e["z2"]), ("p", lambda e: e["p"])):
        cells = []
        for sc, sf in S1.SCOPES:
            X = [e for e in E if sf(e)]
            cells += [S1.fmt(S1.boot(X, f, S1.IS_CB, S1.IS_I)), S1.fmt(S1.boot(X, f, S1.IS_CBS, S1.IS_I))]
        L.append(f"| {nm} | " + " | ".join(cells) + " |")
    L += ["", "By ISD-to-neutral angle bin (pooled, with WEAK):", "", "| cue | < 3° | 3–6° | > 6° |", "|---|---|---|---|"]
    for nm, f in (("z (1.8°)", lambda e: e["z"]), ("z (per-image σ)", lambda e: e["z2"])):
        cells = []
        for lo, hi in S1.ABINS:
            X = [e for e in E if lo <= e["angle_neutral"] < hi]
            cells.append(S1.fmt(S1.boot(X, f, S1.IS_CB, S1.IS_I)))
        L.append(f"| {nm} | " + " | ".join(cells) + " |")
    (DOC / "z_auc.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def cmd_power(a):
    """Item 5: fresh-set power for H29 + V2 vs step - material at a lighter annotation density: per simulated image,
    10 i pairs, 10 m pairs and round(10 n_b / n_i) b pairs drawn without replacement (all if fewer). Development effect
    shrunk by half by SHIFTING the bootstrap D by half the development D (corrected 2026-11-12). 2000 simulated sets (seed 1), each with
    the protocol's image bootstrap (2000, seed 0). Full density reported beside it."""
    DOC.mkdir(parents=True, exist_ok=True)
    Z, desc, keys, by_img = S1D.load()
    B = json.loads((C.OUT / "study1d" / "best.json").read_text())
    ca = B["cells"]
    cr = {}
    for k in keys:
        cr.update(S1D.cells_for(Z[k], "SM", {}, None))
    per = []
    for k in keys:
        rows = {"i": [], "b": [], "m": []}
        for r in by_img[k]:
            t, w = r["t"], r["w4"]
            if r["type"] == "m":
                a_, r_ = ca[t]["wrel_long"], cr[t]["wrel_long"]
                rows["m"].append([0, 0, 0, w * a_, w, w * r_])
            else:
                a_, r_ = ca[t]["wrel"], cr[t]["wrel"]
                rows[r["type"]].append([w * a_, w, w * r_, 0, 0, 0])
        per.append({g: np.array(v).reshape(-1, 6) for g, v in rows.items()})

    def sample(img, rng, light):
        if not light:
            return np.concatenate([img["i"], img["b"], img["m"]]).sum(0)
        ni, nm, nb = len(img["i"]), len(img["m"]), len(img["b"])
        kb = int(round(10 * nb / max(ni, 1)))
        parts = []
        for g, kk, n in (("i", 10, ni), ("m", 10, nm), ("b", kb, nb)):
            if n:
                sel = rng.choice(n, min(kk, n), replace=False)
                parts.append(img[g][sel])
        return np.concatenate(parts).sum(0)

    # shrinkage by SHIFT (corrected 2026-11-12): half the development D is subtracted from every bootstrap D
    _T = sum(np.concatenate([p_["i"], p_["b"], p_["m"]]).sum(0) for p_ in per)
    shift = {lam: 0.5 * ((_T[0] - _T[2]) / _T[1] - lam * (_T[3] - _T[5]) / _T[4]) for lam in (0.25, 0.5)}

    def lower(rows_, idx):
        S_ = rows_[idx].sum(1)
        dr = (S_[:, 0] - S_[:, 2]) / np.maximum(S_[:, 1], 1e-12)
        dc = (S_[:, 3] - S_[:, 5]) / np.maximum(S_[:, 4], 1e-12)
        return np.percentile(dr - 0.25 * dc, 2.5) - shift[0.25], np.percentile(dr - 0.5 * dc, 2.5) - shift[0.5]

    mean_pairs = np.mean([len(p["i"]) + len(p["m"]) + len(p["b"]) for p in per])
    L = ["# Fresh-set power at a lighter annotation density (H29 + V2 vs step − material; effect halved)", "",
         f"Method: `study1e.py power` docstring. Development images: {len(per)}, mean {mean_pairs:.0f} pairs per image; the light design "
         "draws about 10 i + 10 m (+ b in proportion) per image.", "",
         "| N | light: P(D(0.25) lower > 0) | light: P(D(0.5) lower > 0) | full density: P(D(0.25)) | full density: P(D(0.5)) |", "|---|---|---|---|---|"]
    for n in (40, 50, 60):
        idx = np.random.default_rng(0).integers(0, n, (2000, n))
        out = {}
        for light in (True, False):
            rng = np.random.default_rng(1)
            h25 = h5 = 0
            for _ in range(2000):
                imgs = rng.integers(0, len(per), n)
                rows_ = np.array([sample(per[j], rng, light) for j in imgs])
                l25, l5 = lower(rows_, idx)
                h25 += l25 > 0
                h5 += l5 > 0
            out[light] = (h25 / 2000, h5 / 2000)
        L.append(f"| {n} | {out[True][0]:.3f} | {out[True][1]:.3f} | {out[False][0]:.3f} | {out[False][1]:.3f} |")
        print(L[-1], flush=True)
    L += ["", "Caveats: as study1d power (selection on the 25 development images, hence the halving; concentrated effects). The light "
          "design also assumes the annotator's 10 i / 10 m are a random subset of what a full annotation would contain."]
    (DOC / "power_density.md").write_text("\n".join(L) + "\n")


def cmd_power_designs(a):
    """Owner 2026-11-12: power for H29 + V2 vs step - material (development effect halved by shift) for asymmetric
    annotation designs (i, m) per image in {(15, 25), (10, 30), (20, 20)} plus full density, at N = 40 / 50 / 60.
    Per simulated image: n_i i pairs and n_m m pairs drawn without replacement (all if fewer), b pairs in proportion to
    i (round(n_i x n_b / n_i_image)). 2000 simulated sets (seed 1), each with the protocol's image bootstrap (2000,
    seed 0). Pair count = the mean pairs drawn per image x N."""
    DOC.mkdir(parents=True, exist_ok=True)
    Z, desc, keys, by_img = S1D.load()
    B = json.loads((C.OUT / "study1d" / "best.json").read_text())
    ca = B["cells"]
    cr = {}
    for k in keys:
        cr.update(S1D.cells_for(Z[k], "SM", {}, None))
    per = []
    for k in keys:
        rows = {"i": [], "b": [], "m": []}
        for r in by_img[k]:
            t, w = r["t"], r["w4"]
            if r["type"] == "m":
                a_, r_ = ca[t]["wrel_long"], cr[t]["wrel_long"]
                rows["m"].append([0, 0, 0, w * a_, w, w * r_])
            else:
                a_, r_ = ca[t]["wrel"], cr[t]["wrel"]
                rows[r["type"]].append([w * a_, w, w * r_, 0, 0, 0])
        per.append({g: np.array(v).reshape(-1, 6) for g, v in rows.items()})

    def sample(img, rng, design):
        if design is None:
            X = np.concatenate([img["i"], img["b"], img["m"]])
            return X.sum(0), len(X)
        di, dm = design
        ni, nm, nb = len(img["i"]), len(img["m"]), len(img["b"])
        kb = int(round(di * nb / max(ni, 1)))
        parts, cnt = [], 0
        for g, kk, n in (("i", di, ni), ("m", dm, nm), ("b", kb, nb)):
            if n:
                sel = rng.choice(n, min(kk, n), replace=False)
                parts.append(img[g][sel])
                cnt += len(sel)
        return np.concatenate(parts).sum(0), cnt

    # shrinkage by SHIFT (corrected 2026-11-12): half the development D is subtracted from every bootstrap D
    _T = sum(np.concatenate([p_["i"], p_["b"], p_["m"]]).sum(0) for p_ in per)
    shift = {lam: 0.5 * ((_T[0] - _T[2]) / _T[1] - lam * (_T[3] - _T[5]) / _T[4]) for lam in (0.25, 0.5)}

    def lower(rows_, idx):
        S_ = rows_[idx].sum(1)
        dr = (S_[:, 0] - S_[:, 2]) / np.maximum(S_[:, 1], 1e-12)
        dc = (S_[:, 3] - S_[:, 5]) / np.maximum(S_[:, 4], 1e-12)
        return np.percentile(dr - 0.25 * dc, 2.5) - shift[0.25], np.percentile(dr - 0.5 * dc, 2.5) - shift[0.5]

    designs = [("15 i + 25 m", (15, 25)), ("10 i + 30 m", (10, 30)), ("20 i + 20 m", (20, 20)), ("full density", None)]
    if a.designs:
        tag = {"15i25m": "15 i + 25 m", "10i30m": "10 i + 30 m", "20i20m": "20 i + 20 m", "full": "full density"}
        designs = [d for d in designs if d[0] in {tag[x] for x in a.designs}]
    L = ["# Fresh-set power by annotation design (H29 + V2 vs step − material; development effect halved)", "",
         "Method: `study1e.py power-designs` docstring. λ 0.25 primary, λ 0.5 robustness.", "",
         "| design | N | pairs (mean per image × N) | P(D(0.25) lower > 0) | P(D(0.5) lower > 0) |", "|---|---|---|---|---|"]
    res = {}
    for name, dsg in designs:
        for n in a.ns:
            idx = np.random.default_rng(0).integers(0, n, (2000, n))
            rng = np.random.default_rng(1)
            h25 = h5 = 0
            cnts = []
            for _ in range(2000):
                imgs = rng.integers(0, len(per), n)
                S_ = [sample(per[j], rng, dsg) for j in imgs]
                rows_ = np.array([x[0] for x in S_])
                cnts.append(np.mean([x[1] for x in S_]))
                l25, l5 = lower(rows_, idx)
                h25 += l25 > 0
                h5 += l5 > 0
            res[(name, n)] = (h25 / 2000, h5 / 2000, float(np.mean(cnts)) * n)
            L.append(f"| {name} | {n} | {res[(name, n)][2]:.0f} | {res[(name, n)][0]:.3f} | {res[(name, n)][1]:.3f} |")
            print(L[-1], flush=True)
    ok = [(v[2], k) for k, v in res.items() if v[0] >= 0.8]
    L += ["", ("Cheapest design with P(D(0.25)) >= 0.8: **" + min(ok)[1][0] + f", N = {min(ok)[1][1]}** ({min(ok)[0]:.0f} pairs)."
               if ok else "No design in the grid reaches P(D(0.25)) >= 0.8."), "",
          "Caveats: as study1d power (selection on the 25 development images, hence the halving; concentrated effects); "
          "the subsampled designs assume the annotated pairs are a random subset of a full annotation."]
    (DOC / a.out_name).write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["compute", "report", "auc", "power", "power-designs"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--ns", type=int, nargs="+", default=[40, 50, 60], help="power-designs: image counts N")
    ap.add_argument("--designs", nargs="+", default=None, help="power-designs: subset, e.g. '20i20m' '15i25m'")
    ap.add_argument("--out-name", default="power_designs.md")
    a = ap.parse_args()
    cv2.setNumThreads(1)
    {"compute": cmd_compute, "report": cmd_report, "auc": cmd_auc, "power": cmd_power, "power-designs": cmd_power_designs}[a.cmd](a)


if __name__ == "__main__":
    main()
