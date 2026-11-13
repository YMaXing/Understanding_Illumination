#!/usr/bin/env python3
"""Study 1d: per-image ISD uncertainty and bias, pre-declared rule variants, case checks, fresh-set power
(development data: dev v2 + the 15; descriptive; nothing frozen). Reads outputs/study1c/data.json (contour features
with their median step vector v, median ISD u and per-channel noise sv).

    illumination_edge/run.sh study1d.py report            # -> walkthrough/study1d/report.md
    illumination_edge/run.sh study1d.py power             # -> walkthrough/study1d/power.md (best variant)

(a) Calibration contours = step - material contours >= 16 px with extended continuation (type M or R; study1c), not
    z-selected. Frame per contour: e1 = unit direction from its ISD u toward neutral, e2 = u x e1;
    theta1 = atan2(v.e1, v.u), theta2 = atan2(v.e2, v.u) (the step direction's offset from the ISD, toward neutral and
    across); its own noise sigma_th1 = sqrt(sum_c (e1_c sv_c)^2) / |v|. Per image: bias = (median theta1, median theta2);
    spread q68 = the empirical 68th percentile of |theta1 - bias1|; sigma_ISD = sqrt(max(q68^2 - median sigma_th1^2, 0))
    (noise removed: the calibration spread already contains the calibration contours' own noise), floor 0.3 deg.
    Images with < 3 calibration contours use the pooled values (bias = median of the image biases; q68 of the pooled
    within-image residuals, noise removed the same way).
(b) Variants (all: extended-continuation veto, per contour, H29 base, (t, w) by leave-one-image-out maximising the
    pooled weight-form D(0.25) vs H29-only on the other 24; t in {-1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4}, w in {1, 2, 3, 4, 6}):
    V1  z as Study 1c (Monte Carlo: own noise + constant 1.8 deg ISD error);
    V2  z = (p - 0.5) / sigma_p, sigma_p = sqrt(sigma_th1^2 + sigma_ISD,img^2) / theta_un (theta_un = angle(u, n));
    V3  as V2 after rotating u by the image bias (u' = norm(u + tan(b1) e1 + tan(b2) e2)), p and sigma recomputed;
    V4  V3 + strong-step guard: m = 1 when the contour's |dpar|_c >= 4; run only if V3's strongest-bin (|dpar| > 4)
        recall cost vs H29-only (pooled) > 0.03.
    V2g (declared 2026-11-12) V2 + the same strong-step guard. Chosen over V2 only if its pooled D(0.25) CI lower bound
        (H29 + V vs step - material) is higher and its pooled colour-blind harm removed drops by < 0.05.
    m = sigmoid(-(z - t) / w); soft x m(nearest detection); weight form as the validation metric (all pairs).
(c) Case checks: visaria_keval_076, amir_adnan_096 (recall losses); baskar_akilan_047, acharya_mrudula_039 (gains).
power: the best variant (highest pooled D(0.25) of H29 + V vs step - material); its per-image development effect
    shrunk by half by SHIFTING the bootstrap distribution of D by half the development D (corrected 2026-11-12: the earlier
    scaling of the arm numerators left the power unchanged); 25 development images resampled to N
    (2000 simulated sets, seed 1), each with the protocol's image bootstrap (2000, seed 0).
"""

import argparse
import json
from pathlib import Path

import numpy as np

import common as C
import study1b_cues as S1
import study1c as S1C
import walkthrough as W

HERE = Path(__file__).resolve().parent
DOC = HERE / "walkthrough" / "study1d"
OUT = C.OUT / "study1d"
T_GRID = [-1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4]
W_GRID = [1, 2, 3, 4, 6]
FLOOR = np.radians(0.3)
CASES_LOSS = ["visaria_keval_076", "amir_adnan_096"]
CASES_GAIN = ["baskar_akilan_047", "acharya_mrudula_039"]


def frame(u):
    n = S1.NEUTRAL if u @ S1.NEUTRAL > 0 else -S1.NEUTRAL
    e1 = n - (n @ u) * u
    nn = np.linalg.norm(e1)
    if nn < 1e-9:
        return None
    e1 /= nn
    return e1, np.cross(u, e1), float(np.arccos(np.clip(u @ n, -1, 1)))


def angles(f):
    v, u, sv = np.array(f["v"]), np.array(f["u"]), np.array(f["sv"])
    fr = frame(u)
    if fr is None or np.linalg.norm(v) < 1e-9:
        return None
    e1, e2, th = fr
    return dict(t1=float(np.arctan2(v @ e1, v @ u)), t2=float(np.arctan2(v @ e2, v @ u)),
                s1=float(np.sqrt(np.sum((e1 * sv) ** 2)) / np.linalg.norm(v)), th=th)


def calibrate(Z):
    cal = {}
    resid_all, noise_all, biases = [], [], []
    for key, d in Z.items():
        F = d["arms"]["SM"]["feats"]
        A = [angles(f) for f in F.values() if f and f["n"] >= 16 and (f["cM"] or f["cR"])]
        A = [a for a in A if a]
        cal[key] = dict(n=len(A), A=A)
        if len(A) >= 3:
            b1, b2 = np.median([a["t1"] for a in A]), np.median([a["t2"] for a in A])
            biases.append((b1, b2))
            resid_all += [abs(a["t1"] - b1) for a in A]
            noise_all += [a["s1"] ** 2 for a in A]
    pb = (float(np.median([b[0] for b in biases])), float(np.median([b[1] for b in biases])))
    pq = float(np.percentile(resid_all, 68))
    ps = max(np.sqrt(max(pq ** 2 - np.median(noise_all), 0)), FLOOR)
    for key, c in cal.items():
        A = c["A"]
        if len(A) >= 3:
            b1, b2 = float(np.median([a["t1"] for a in A])), float(np.median([a["t2"] for a in A]))
            q = float(np.percentile([abs(a["t1"] - b1) for a in A], 68))
            s = max(np.sqrt(max(q ** 2 - np.median([a["s1"] ** 2 for a in A]), 0)), FLOOR)
            c.update(b1=b1, b2=b2, q68=q, sigma=float(s), src="image")
        else:
            c.update(b1=pb[0], b2=pb[1], q68=pq, sigma=float(ps), src="pooled")
    return cal, dict(b1=pb[0], b2=pb[1], q68=pq, sigma=float(ps))


def z_variant(f, c, var):
    if f is None:
        return None
    if var == "V1":
        return f["z"]
    v, u, sv = np.array(f["v"]), np.array(f["u"]), np.array(f["sv"])
    if var == "V3":
        fr = frame(u)
        if fr is None:
            return None
        e1, e2, _ = fr
        u = u + np.tan(c["b1"]) * e1 + np.tan(c["b2"]) * e2
        u /= np.linalg.norm(u)
    fr = frame(u)
    if fr is None or np.linalg.norm(v) < 1e-9:
        return None
    e1, e2, th = fr
    if th < np.radians(0.05):
        return None
    p = np.arctan2(v @ e1, v @ u) / th
    s1 = np.sqrt(np.sum((e1 * sv) ** 2)) / np.linalg.norm(v)
    return float((p - 0.5) / (np.sqrt(s1 ** 2 + c["sigma"] ** 2) / th))


def p_variant(f, c, var):
    v, u = np.array(f["v"]), np.array(f["u"])
    if var == "V3":
        e1, e2, _ = frame(u)
        u = u + np.tan(c["b1"]) * e1 + np.tan(c["b2"]) * e2
        u /= np.linalg.norm(u)
    fr = frame(u)
    e1, e2, th = fr
    return float(np.arctan2(v @ e1, v @ u) / th)


def cells_for(d, base, zmap, prm):
    A = d["arms"][base]
    m_of = {}
    for k, f in A["feats"].items():
        if prm is None or f is None or f["cM"] or f["cR"]:
            m_of[int(k)] = 1.0
            continue
        if prm.get("guard") and f["dpar"] is not None and f["dpar"] >= 4:
            m_of[int(k)] = 1.0
            continue
        z = zmap.get(k)
        m_of[int(k)] = 1.0 / (1.0 + np.exp((z - prm["t"]) / prm["w"])) if z is not None else 1.0
    out = {}
    for t, z in A["zones"].items():
        s_ = np.array(z["wi"], dtype=np.float32)
        mm = np.array([m_of.get(int(c), 1.0) for c in z["cid"]]) if len(s_) else np.zeros(0)
        rel = np.where(mm >= 1.0, s_, 1.0 - (1.0 - s_.astype(np.float64)) * mm) < 0.5 if len(s_) else np.zeros(0, bool)
        out[t] = dict(wrel=bool(rel.any()), wrel_long=bool((rel & np.array(z["nl"], bool)).any()) if len(s_) else False,
                      harm=bool((rel & np.array(z["gh"], bool)).any()) if len(s_) else False)
    return out


def load():
    Z = json.loads((C.OUT / "study1c" / "data.json").read_text())
    desc = {}
    for setname in ("dev", "heldout"):
        for r in json.loads(S1.DESC[setname].read_text())["recs"]:
            desc[str(r["t"])] = r
    keys = sorted(Z)
    by_img = {k: [] for k in keys}
    for k in keys:
        for t in Z[k]["arms"]["SM"]["zones"]:
            r = desc[t]
            by_img[k].append(dict(t=t, image=k, type=r["type"], w4=float(r["w4"])))
    return Z, desc, keys, by_img


def run_variant(Z, keys, by_img, base_cells, zmaps, guard=False):
    grid = {}
    for t in T_GRID:
        for w in W_GRID:
            grid[(t, w)] = {k: cells_for(Z[k], "H29", zmaps[k], dict(t=t, w=w, guard=guard)) for k in keys}
    oof, chosen = {}, {}
    for k_out in keys:
        tr = [k for k in keys if k != k_out]
        R = [r for k in tr for r in by_img[k]]
        best, bk = -1e9, None
        for tw, cl in grid.items():
            merged = {}
            for k in tr:
                merged.update(cl[k])
            dv = S1C.stats(R, merged, base_cells["H29"], tr, reps=1)[0.25][0]
            if dv > best:
                best, bk = dv, tw
        chosen[k_out] = bk
        oof.update(grid[bk][k_out])
    return oof, chosen


def loo(R_by, keys, ca, cr, lam):
    vals = []
    for k in keys:
        kk = [x for x in keys if x != k]
        R = [r for x in kk for r in R_by[x]]
        vals.append(S1C.stats(R, ca, cr, kk, reps=1)[lam][0])
    return min(vals), max(vals)


def cmd_report(a):
    DOC.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    Z, desc, keys, by_img = load()
    c1b = {e["t"]: e for e in json.loads((C.OUT / "study1b" / "cues.json").read_text())["pairs"]}
    cal, pooled = calibrate(Z)
    L = ["# Study 1d: per-image ISD uncertainty and bias, rule variants, case checks (development data; descriptive)", "",
         "Dev v2 + the 15. Definitions: `study1d.py` docstring. Weight form; all pairs; image-bootstrap CIs (2000, seed 0).", "",
         "## (a) Per-image calibration from extended-continuation contours (degrees)", "",
         "| image | set | contours | source | bias toward neutral (θ1) | bias across (θ2) | q68 of \\|θ1 − bias\\| | median own noise | σ_ISD (noise removed) |",
         "|---|---|---|---|---|---|---|---|---|"]
    deg = np.degrees
    for k in keys:
        c = cal[k]
        nz = np.sqrt(np.median([x["s1"] ** 2 for x in c["A"]])) if c["A"] else float("nan")
        L.append(f"| {k.split('|')[1]} | {'dev' if k.startswith('dev') else '15'} | {c['n']} | {c['src']} | {deg(c['b1']):+.2f} | {deg(c['b2']):+.2f} | "
                 f"{deg(c['q68']):.2f} | {deg(nz):.2f} | {deg(c['sigma']):.2f} |")
    L += ["", f"Pooled fallback: bias {deg(pooled['b1']):+.2f} / {deg(pooled['b2']):+.2f}, q68 {deg(pooled['q68']):.2f}, σ_ISD {deg(pooled['sigma']):.2f}. "
          f"Constant used by V1: 1.80. Images on the fallback: {sum(c['src'] == 'pooled' for c in cal.values())}.", ""]
    # z maps
    zmaps = {v: {k: {cid: z_variant(f, cal[k], v) for cid, f in Z[k]["arms"]["H29"]["feats"].items()} for k in keys} for v in ("V1", "V2", "V3")}
    base_cells = {b: {} for b in ("SM", "H29")}
    for k in keys:
        for b in ("SM", "H29"):
            base_cells[b].update(cells_for(Z[k], b, {}, None))
    res = {}
    for v in ("V1", "V2", "V3"):
        res[v] = run_variant(Z, keys, by_img, base_cells, zmaps[v])
    scopes = (("dev", [k for k in keys if k.startswith("dev|")]), ("the 15", [k for k in keys if k.startswith("heldout|")]), ("pooled", keys))

    def cost_tables(v):
        ca = res[v][0]
        rows = []
        for refn, cr in (("H29-only", base_cells["H29"]), ("SM", base_cells["SM"])):
            for sc, ks in scopes:
                R = [r for k in ks for r in by_img[k]]
                IB = [r for r in R if r["type"] != "m"]
                bins = []
                for lo, hi in S1.DBINS:
                    Y = [r for r in IB if np.isfinite(desc[r["t"]]["dpar"]) and lo <= abs(desc[r["t"]]["dpar"]) < hi]
                    bins.append(sum(r["w4"] for r in Y if cr[r["t"]]["wrel"] and not ca[r["t"]]["wrel"]) / max(sum(r["w4"] for r in Y), 1e-12))
                tot = sum(r["w4"] for r in IB if cr[r["t"]]["wrel"] and not ca[r["t"]]["wrel"]) / max(sum(r["w4"] for r in IB), 1e-12)
                CB = [r for r in R if r["type"] == "m" and desc[r["t"]].get("failure") == "precision" and desc[r["t"]].get("class") == "P-COLOURBLIND"]
                hb = [r for r in CB if cr[r["t"]]["harm"]]
                rem = sum(r["w4"] for r in hb if not ca[r["t"]]["harm"]) / max(sum(r["w4"] for r in hb), 1e-12)
                rows.append((refn, sc, bins, tot, rem, len(hb)))
        return rows

    res["V2g"] = run_variant(Z, keys, by_img, base_cells, zmaps["V2"], guard=True)       # declared 2026-11-12 (owner)
    zmaps["V2g"] = zmaps["V2"]
    v3_cost = [r for r in cost_tables("V3") if r[0] == "H29-only" and r[1] == "pooled"][0][2][-1]
    run_v4 = v3_cost > 0.03
    if run_v4:
        zmaps["V4"] = zmaps["V3"]
        res["V4"] = run_variant(Z, keys, by_img, base_cells, zmaps["V3"], guard=True)
    L += [f"## (b) Variants (H29 base; veto: extended continuation; (t, w) by LOIO, w grid {W_GRID})", "",
          f"V3's strongest-bin (|dpar| > 4) recall cost vs H29-only, pooled: {v3_cost:.3f} → V4 {'run' if run_v4 else 'not run'} (threshold 0.03).", "",
          "| variant | comparison | scope | Δrecall | Δconf_long | D(0.25) [CI]; LOO | D(0.5) [CI]; LOO |", "|---|---|---|---|---|---|---|"]
    fm = lambda t, l: f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]{' ✓' if t[1] > 0 else ''}; {l[0]:+.4f} to {l[1]:+.4f}"
    best, best_v = -1e9, None
    summary = {}
    for v in res:
        ca = res[v][0]
        for refn, cr in (("vs step − material", base_cells["SM"]), ("vs H29-only", base_cells["H29"])):
            for sc, ks in scopes:
                R = [r for k in ks for r in by_img[k]]
                o = S1C.stats(R, ca, cr, ks)
                l25, l5 = loo(by_img, ks, ca, cr, 0.25), loo(by_img, ks, ca, cr, 0.5)
                L.append(f"| {v} | {refn} | {sc} | {o['dr']:+.4f} | {o['dc']:+.4f} | {fm(o[0.25], l25)} | {fm(o[0.5], l5)} |")
                summary[(v, refn, sc)] = o
                if refn == "vs step − material" and sc == "pooled" and o[0.25][0] > best:
                    best, best_v = o[0.25][0], v
    L += ["", "Chosen (t, w): " + "; ".join(f"{v}: " + ", ".join(f"{tw}×{sum(1 for x in res[v][1].values() if x == tw)}" for tw in sorted(set(res[v][1].values()))) for v in res), ""]
    L += ["### Recall cost by |dpar| bin and colour-blind harm removed", "",
          "| variant | reference | scope | " + " | ".join(f"\\|dpar\\| {lo}–{hi if hi < 99 else '∞'}" for lo, hi in S1.DBINS) + " | i+b total | CB harm removed |",
          "|---|---|---|" + "---|" * len(S1.DBINS) + "---|---|"]
    for v in res:
        for refn, sc, bins, tot, rem, nh in cost_tables(v):
            L.append(f"| {v} | {refn} | {sc} | " + " | ".join(f"{x:.3f}" for x in bins) + f" | {tot:.3f} | {rem:.2f} ({nh}) |")
    # V2g decision rule (declared 2026-11-12): V2g over V2 only if its pooled D(0.25) lower bound vs SM is higher AND its
    # colour-blind harm removed (pooled, vs SM) drops by < 0.05
    lb = {v: summary[(v, "vs step − material", "pooled")][0.25][1] for v in ("V2", "V2g")}
    hr = {v: [r for r in cost_tables(v) if r[0] == "SM" and r[1] == "pooled"][0][4] for v in ("V2", "V2g")}
    pick = "V2g" if (lb["V2g"] > lb["V2"] and hr["V2"] - hr["V2g"] < 0.05) else "V2"
    L += ["", f"**V2g vs V2 (declared rule):** D(0.25) lower bound vs step − material: V2 {lb['V2']:+.4f}, V2g {lb['V2g']:+.4f}; "
          f"colour-blind harm removed: V2 {hr['V2']:.2f}, V2g {hr['V2g']:.2f} (drop {hr['V2'] - hr['V2g']:+.2f}). **Chosen: {pick}.**", ""]
    best_v = pick
    L += [f"**Bundle variant carried forward:** H29 + {best_v}.", ""]
    # ---- (c) case checks
    L += ["## (c) Case checks", "", "### Recall losses", ""]
    for img in CASES_LOSS:
        k = next(x for x in keys if x.endswith("|" + img))
        c = cal[k]
        F = Z[k]["arms"]["H29"]["feats"]
        X = by_img[k]
        angs = [c1b[r["t"]]["angle_neutral"] for r in X if r["t"] in c1b]
        U = np.array([f["u"] for f in Z[k]["arms"]["SM"]["feats"].values() if f])
        umed = np.median(U, 0)
        umed /= np.linalg.norm(umed)
        L += [f"**{img}**: ISD-to-neutral angle (pair medians) {np.median(angs):.1f}° [{min(angs):.1f}, {max(angs):.1f}]; "
              f"calibration {c['n']} contours ({c['src']}): bias θ1 {deg(c['b1']):+.2f}°, θ2 {deg(c['b2']):+.2f}°, q68 {deg(c['q68']):.2f}°, σ_ISD {deg(c['sigma']):.2f}°.", "",
              "| pair | type | \\|dpar\\| | pair p / z (1b) | lost under | contour (n px) | contour p (V1 / V3) | contour z V1 / V2 / V3 | contour θ1 − bias (°) | rank of \\|θ1 − bias\\| among calibration | local ISD vs image median ISD (°) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in X:
            if r["type"] == "m":
                continue
            lost = [v for v in res if base_cells["H29"][r["t"]]["wrel"] and not res[v][0][r["t"]]["wrel"]]
            if not lost:
                continue
            zn = Z[k]["arms"]["H29"]["zones"][r["t"]]
            cids = sorted({str(cid) for cid, w_ in zip(zn["cid"], zn["wi"]) if w_ < 0.5})
            for cid in cids:
                f = F.get(cid)
                if not f:
                    continue
                an = angles(f)
                if an is None:
                    continue
                dev_ = an["t1"] - c["b1"]
                rank = np.mean([abs(x["t1"] - c["b1"]) <= abs(dev_) for x in c["A"]]) if c["A"] else float("nan")
                uu = np.array(f["u"])
                fz = lambda x, n=1: "–" if x is None else f"{x:+.{n}f}"
                L.append(f"| {r['t']} | {r['type']} | {abs(desc[r['t']]['dpar']):.2f} | {fz(c1b[r['t']]['p'], 2)} / {fz(c1b[r['t']]['z'])} | {', '.join(lost)} | {cid} ({f['n']}) | "
                         f"{fz(f['p'], 2)} / {fz(p_variant(f, c, 'V3'), 2)} | {fz(zmaps['V1'][k][cid])} / {fz(zmaps['V2'][k][cid])} / {fz(zmaps['V3'][k][cid])} | "
                         f"{deg(dev_):+.2f} | {rank:.2f} | {deg(np.arccos(np.clip(uu @ umed, -1, 1))):.2f} |")
        L.append("")
    L += ["### Gains: which confusions the rule removes (H29 + best variant vs H29-only; also V1)", ""]
    for img in CASES_GAIN:
        k = next(x for x in keys if x.endswith("|" + img))
        L += [f"**{img}**", "", "| variant | m pairs un-relaxed | by primary class | flags among them (P-FOLD-SHADING?, P-PARALLEL, P-LABEL?, LAP-FP?) | weight-harmful under H29 |", "|---|---|---|---|---|"]
        for v in sorted({"V1", best_v}):
            X = [r for r in by_img[k] if r["type"] == "m" and base_cells["H29"][r["t"]]["wrel"] and not res[v][0][r["t"]]["wrel"]]
            from collections import Counter
            cls = Counter(desc[r["t"]].get("class") if desc[r["t"]].get("failure") else "not a frozen confusion" for r in X)
            fl = Counter()
            for r in X:
                d_ = desc[r["t"]]
                if W.fold_shading(d_):
                    fl["P-FOLD-SHADING?"] += 1
                for f_ in ("P-PARALLEL", "P-LABEL?", "LAP-FP?"):
                    if f_ in (d_.get("flags") or []):
                        fl[f_] += 1
            hw = sum(base_cells["H29"][r["t"]]["harm"] for r in X)
            L.append(f"| {v} | {len(X)} | " + ", ".join(f"{a} {b}" for a, b in cls.most_common()) + f" | {dict(fl) or 'none'} | {hw} |")
        L.append("")
    (OUT / "best.json").write_text(json.dumps(dict(best=best_v, cells={t: c for t, c in res[best_v][0].items()},
                                                   chosen={k: list(v) for k, v in res[best_v][1].items()},
                                                   cal={k: {kk: vv for kk, vv in c.items() if kk != "A"} for k, c in cal.items()})))
    rd = DOC / "report.reading.md"
    if rd.exists():
        L += ["", rd.read_text().rstrip()]
    (DOC / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def cmd_power(a):
    Z, desc, keys, by_img = load()
    B = json.loads((OUT / "best.json").read_text())
    ca = B["cells"]
    cr = {}
    for k in keys:
        cr.update(cells_for(Z[k], "SM", {}, None))
    rows = []
    for k in keys:
        X = by_img[k]
        ib = [r for r in X if r["type"] != "m"]
        m = [r for r in X if r["type"] == "m"]
        rows.append([sum(r["w4"] * ca[r["t"]]["wrel"] for r in ib), sum(r["w4"] for r in ib), sum(r["w4"] * cr[r["t"]]["wrel"] for r in ib),
                     sum(r["w4"] * ca[r["t"]]["wrel_long"] for r in m), sum(r["w4"] for r in m), sum(r["w4"] * cr[r["t"]]["wrel_long"] for r in m)])
    X = np.array(rows)
    Xh = X                     # shrinkage is a SHIFT of the bootstrap distribution (corrected 2026-11-12; scaling the
    #                            per-pair differences would scale every bootstrap D alike and leave the power unchanged)

    def lower(rows_, idx):
        S_ = rows_[idx].sum(1)
        dr = (S_[:, 0] - S_[:, 2]) / np.maximum(S_[:, 1], 1e-12)
        dc = (S_[:, 3] - S_[:, 5]) / np.maximum(S_[:, 4], 1e-12)
        return np.percentile(dr - 0.25 * dc, 2.5) - shift[0.25], np.percentile(dr - 0.5 * dc, 2.5) - shift[0.5]

    point = lambda R_, lam: (R_[:, 0].sum() - R_[:, 2].sum()) / R_[:, 1].sum() - lam * (R_[:, 3].sum() - R_[:, 5].sum()) / R_[:, 4].sum()
    shift = {lam: 0.5 * point(X, lam) for lam in (0.25, 0.5)}
    L = ["# Fresh-set power for the best Study-1d variant (development effect shrunk by half, by shift)", "",
         f"Arm: H29 + {B['best']} vs step − material (weight form). Development D(0.25) {point(X, 0.25):+.4f}, D(0.5) {point(X, 0.5):+.4f}; "
         f"after halving (shift): D(0.25) {0.5 * point(X, 0.25):+.4f}, D(0.5) {0.5 * point(X, 0.5):+.4f}. Simulation: `study1d.py` docstring.", "",
         "| fresh images N | P(D(0.25) lower > 0) | P(D(0.5) lower > 0) |", "|---|---|---|"]
    rng = np.random.default_rng(1)
    res = {}
    for n in (15, 30, 45, 60, 90, 120, 180, 240):
        idx = np.random.default_rng(0).integers(0, n, (2000, n))
        h25 = h5 = 0
        for _ in range(2000):
            sim = Xh[rng.integers(0, len(Xh), n)]
            l25, l5 = lower(sim, idx)
            h25 += l25 > 0
            h5 += l5 > 0
        res[n] = (h25 / 2000, h5 / 2000)
        L.append(f"| {n} | {res[n][0]:.3f} | {res[n][1]:.3f} |")
        print(L[-1], flush=True)
    need = {lam: next((n for n, v in res.items() if v[j] >= 0.8), None) for j, lam in enumerate((0.25, 0.5))}
    L += ["", f"Smallest N in the grid with ≥ 80% power: D(0.25) {need[0.25] or '> 240'}; D(0.5) {need[0.5] or '> 240'}.", "",
          "Caveats: the 25 development images selected the rule (hence the halving); resampling 25 images limits the variety of "
          "simulated sets; the effect is concentrated in a few images, so power depends strongly on how often such images occur."]
    DOC.mkdir(parents=True, exist_ok=True)
    (DOC / "power.md").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["report", "power"])
    a = ap.parse_args()
    {"report": cmd_report, "power": cmd_power}[a.cmd](a)


if __name__ == "__main__":
    main()
