#!/usr/bin/env python3
"""Phase 8h (parallel; CPU only; train + val only; diagnostics only, no bundles). Definitions: METRICS.md "Phase 8h
(parallel)". Outputs under outputs/phase8h/.

    edge_pipeline/run_cpu.sh tools/phase8h.py collect [--workers 24]    # per-image records (+ step responses, Part 2)
    edge_pipeline/run_cpu.sh tools/phase8h.py part4 | part5 | part3 | part2 | part1
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase8b_regions import labels, pool, sets_of  # noqa: E402
from edge_pipeline import harness as HA  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402

OUT = SRC.OUT / "phase8h"
REC = OUT / "records"
V1B = SRC.OUT / "bundles"
BASE = "illum_only_regions_v1"
CS = SRC.OUT / "phase8f" / "cscores"
G8 = SRC.OUT / "phase8g" / "records"
LN14 = float(np.log(1.4))
CHANNELS = ("occlusion", "fold", "laplacian")


def up(a, H, W):
    h, w = a.shape[:2]
    return a[(np.arange(H) * h // H)][:, (np.arange(W) * w // W)]


def _one(job):
    import cv2
    cv2.setNumThreads(1)
    from scipy import ndimage as ndi
    SRC.ie_path()
    import annotate_pairs as AP
    import common as C
    import validation as V
    from edge_pipeline import adapters as AD
    from edge_pipeline import bundle as BU
    from edge_pipeline import cues as CU
    from edge_pipeline import labels as LB
    from edge_pipeline import policy as PO
    from edge_pipeline import split_trace as ST
    from edge_pipeline.policy import dist_to
    setname, stem, pairs = job
    ev, _, _ = AD.load(setname, stem)
    paths = AD.image_inputs(setname, stem)
    img = C.load_rgb(paths["image"])
    p, valid = C.log_rgb(img), C.valid_mask(img)
    H, W = valid.shape
    b = BU.read(V1B / BASE, stem)
    w, g = b.w, b.graph
    isd = b.isd.astype(np.float64)
    cfg = HA.policy_config(b)
    a1 = HA.illum_node_set(b)
    cells = HA.combined_cells(w, pairs)
    ang = LB.angle_classes(setname, stem, pairs)
    fm = g.raster(g.labels["p_mat"] >= 0.5, False, bool)
    h29, rel, drp = (ev.get(k).astype(bool) for k in ("mat.edges_h29", "h35.released", "h35.dropped_short"))
    if not np.array_equal(fm, h29 & ~(rel | drp)):
        raise ValueError(f"{stem}: final material differs from H29 minus release and piece drop")
    cand, surf, S, Dm, cs = (ev.get(k) for k in ("h35.cand", "h35.surface", "h35.S", "h35.D_S", "h35.cos"))
    cand = cand.astype(bool)
    raw = ev.get("step.raw").astype(bool)
    sup_r = g.raster(PO.effective_suppressed(g, cfg), False, bool)
    inf = np.full((H, W), np.inf)
    d_fm, d_h29, d_raw = (dist_to(m) if m.any() else inf for m in (fm, h29, raw))
    rem = rel | drp
    if rem.any():
        d_rem, i_rem = ndi.distance_transform_edt(~rem, return_indices=True)
    else:
        d_rem, i_rem = inf, None
    d_a1, i_a1 = ndi.distance_transform_edt(~a1, return_indices=True) if a1.any() else (inf, None)
    lab_a1, _ = ndi.label(a1, structure=np.ones((3, 3), bool))
    lab_h29, _ = ndi.label(h29, structure=np.ones((3, 3), bool))
    rel_piece = np.zeros(lab_h29.max() + 1, bool)
    rel_piece[np.unique(lab_h29[rel])] = True
    rel_piece[0] = False
    lab_c, _ = CU.contours(raw)
    with np.load(CS / f"{stem}.npz") as z:
        logit = dict(zip(z["ids"].tolist(), z["logit"].tolist()))
    ch = dict(occlusion=up(ev.get("geom.depth_edge_mask").astype(bool), H, W), fold=up(ev.get("geom.fold_w_net") < 0.5, H, W),
              laplacian=up(ev.get("geom.laplacian_w_net") < 0.5, H, W))
    d_ch = {k: (dist_to(m) if m.any() else inf) for k, m in ch.items()}
    D = ev.get("geom.D").astype(np.float64)
    nv = ev.get("geom.normal_valid").astype(bool) & ~ev.get("geom.sky_mask").astype(bool) & np.isfinite(D) & (D > 0)
    Ds = ndi.gaussian_filter(np.where(np.isfinite(D), D, np.nanmedian(D)), 1.0)
    kap = -ndi.laplace(Ds) / np.maximum(Ds, 1e-6)
    k90 = float(np.percentile(kap[nv], 90)) if nv.any() else float("nan")
    h, wn = D.shape
    bad = np.zeros(valid.shape, bool)
    out = []
    for pr in pairs:
        q = pr["q"]
        c = cells[pr["t"]]
        ar, ac, br, bc = (float(q[k]) for k in ("a_row", "a_col", "b_row", "b_col"))
        L_ = float(np.hypot(br - ar, bc - ac))
        u = np.array([br - ar, bc - ac]) / max(L_, 1e-9)
        er, ec = ar + pr["edge_pos"] * u[0], ac + pr["edge_pos"] * u[1]
        ei = (int(np.clip(round(er), 0, H - 1)), int(np.clip(round(ec), 0, W - 1)))
        zr, zc, _, _ = V.band(q, (H, W), pr["edge_pos"])
        rr, cc = CU.disc_pixels(raw, er, ec, 3.0)
        _, sr, sc, _, _ = ST.segment(q, (H, W))
        ts = np.arange(len(sr)) * 0.5
        rec = dict(t=pr["t"], type=pr["type"], w4=float(pr["w4"]), cls=ang[pr["t"]][1], e=[float(er), float(ec)],
                   wrel=bool(c["wrel"]), wrel_long=bool(c["wrel_long"]), relax=float(c["relax"]),
                   zone_min_w=float(w[zr, zc].min()) if len(zr) else 1.0, nostep=bool(len(rr) == 0), d_step=float(d_raw[ei]),
                   mat_near3=bool(d_fm[ei] <= 3.0),
                   coinc={k: bool(d_ch[k][ei] <= 3.0) for k in CHANNELS}, cross={k: bool((d_ch[k][sr, sc] <= 2.0).any()) for k in CHANNELS})
        oc = d_ch["occlusion"][sr, sc] <= 2.0
        if oc.any():
            rec["occl_dist"] = float(np.min(np.abs(ts[oc] - pr["edge_pos"])))
        # Part 4: relaxed m pairs
        if pr["type"] == "m" and c["wrel_long"] and i_a1 is not None:
            ps = (int(i_a1[0][ei]), int(i_a1[1][ei]))
            dstar = float(np.hypot(ps[0] - er, ps[1] - ec))
            k = lab_a1[ps]
            r0, r1, c0, c1 = max(ps[0] - 5, 0), min(ps[0] + 6, H), max(ps[1] - 5, 0), min(ps[1] + 6, W)
            yy, xx = np.nonzero(lab_a1[r0:r1, c0:c1] == k)
            yy, xx = yy + r0, xx + c0
            keep = (yy - ps[0]) ** 2 + (xx - ps[1]) ** 2 <= 25
            yy, xx = yy[keep], xx[keep]
            theta = None
            if len(yy) >= 3:
                X = np.c_[yy, xx].astype(float)
                X -= X.mean(0)
                ev_, V_ = np.linalg.eigh(np.cov(X.T))
                t_ = V_[:, -1]
                bnd = np.array([-u[1], u[0]])                    # the boundary tangent: normal to u (row, col)
                theta = float(np.degrees(np.arccos(min(1.0, abs(float(t_ @ bnd))))))
            h29_2 = bool(d_h29[ps] <= 2.0)
            fm_d = float(d_fm[ps])
            if h29_2 and fm_d > 2.0:
                cl = "B"
                rp = (int(i_rem[0][ps]), int(i_rem[1][ps])) if i_rem is not None else None
                sub = ("release" if rel[rp] else "piece_drop") if rp is not None else "unknown"
            elif dstar <= 2.0 and theta is not None and theta <= 30.0:
                cl, sub = ("D", "") if fm_d <= 6.0 else ("A", "")
            elif (theta is not None and theta > 30.0 and dstar <= 5.0) or (2.0 < dstar <= 5.0):
                cl, sub = "C", ("angle" if theta is not None and theta > 30.0 else "distance")
            else:
                cl, sub = "E", ("far" if dstar > 5.0 else "no_orientation")
            cid = int(lab_c[ps])
            rec["p4"] = dict(cls=cl, sub=sub, dstar=dstar, theta=theta, fm_dist=fm_d, h29_within2=h29_2, contour=cid,
                             logit=logit.get(cid) if cid else None)
        # Part 3: missed shadow pairs
        if pr["type"] == "i" and not c["wrel"]:
            if not len(rr):
                p3 = dict(cls="no_step")
            elif sup_r[rr, cc].all() and not a1[rr, cc].any():
                r0, r1, c0, c1 = max(ei[0] - 6, 0), min(ei[0] + 7, H), max(ei[1] - 6, 0), min(ei[1] + 7, W)
                sm = np.zeros((r1 - r0, c1 - c0), bool)
                sm[rr - r0, cc - c0] = True
                near = (ndi.distance_transform_edt(~sm) <= 2.0) & fm[r0:r1, c0:c1]
                my, mx = np.nonzero(near)
                my, mx = my + r0, mx + c0
                why = []
                for y_, x_ in zip(my, mx):
                    if cand[y_, x_]:
                        sv = S[surf[y_, x_]] if surf[y_, x_] >= 0 else np.nan
                        why.append("fit_failed" if not (sv > 0) else "D_ge_2" if not (Dm[y_, x_] < 2.0) else "cos_lt_0.5" if not (cs[y_, x_] >= 0.5) else "released?")
                    else:
                        why.append("piece_survived" if rel_piece[lab_h29[y_, x_]] else "untouched")
                vals, cnt = np.unique(why, return_counts=True) if why else (np.array(["none"]), np.array([1]))
                p3 = dict(cls="switched_off", reason=str(vals[np.argmax(cnt)]), reasons={str(v): int(n) for v, n in zip(vals, cnt)},
                          h35_candidate=bool(any(x not in ("untouched", "piece_survived") for x in why)))
            elif rec["zone_min_w"] < 1.0:
                p3 = dict(cls="relaxed_below")
            else:
                p3 = dict(cls="other")
            rec["p3"] = p3
        # Part 2: no-step shadow pairs
        if pr["type"] == "i" and rec["nostep"]:
            ia, ib = tuple(int(round(x)) for x in (ar, ac)), tuple(int(round(x)) for x in (br, bc))
            ma, mb = AP.patch_stats(p, valid, bad, *ia, int(q["half_a"]))[0], AP.patch_stats(p, valid, bad, *ib, int(q["half_b"]))[0]
            na, nb = AP.patch_stats(isd, valid, bad, *ia, int(q["half_a"]))[0], AP.patch_stats(isd, valid, bad, *ib, int(q["half_b"]))[0]
            dk = float("nan")
            if all(np.all(np.isfinite(x)) for x in (ma, mb, na, nb)):
                nbar = na / np.linalg.norm(na) + nb / np.linalg.norm(nb)
                nbar /= np.linalg.norm(nbar)
                dark, bright = (ma, mb) if ma.mean() <= mb.mean() else (mb, ma)
                dk = float((dark - bright) @ nbar)
            yn, xn = ei[0] * h // H, ei[1] * wn // W
            win = kap[max(yn - 1, 0):yn + 2, max(xn - 1, 0):xn + 2]
            km = float(np.max(win)) if win.size else float("nan")
            rec["p2"] = dict(darkening=dk, kappa=km, k90=k90, concave=bool(np.isfinite(km) and km >= k90))
        out.append(rec)
    R = dict(set=setname, stem=stem, split=SRC.split_of(stem), glossy=bool(SRC.split_table()[stem].get("glossy_pool")), shape=[H, W],
             image=str(paths["image"]), pairs=out)
    REC.mkdir(parents=True, exist_ok=True)
    (REC / f"{stem}.json").write_text(json.dumps(R, default=float))
    return dict(stem=stem, n=len(out), n_p4=sum("p4" in r for r in out), n_p3=sum("p3" in r for r in out), n_p2=sum("p2" in r for r in out))


def cmd_collect(a):
    T = labels()
    res = pool(_one, [(s, st, T[(s, st)]) for s, st in SRC.jobs_42() + SRC.jobs_38()], a.workers)
    jobs = []
    for _, st in SRC.jobs_42() + SRC.jobs_38():
        R = json.loads((REC / f"{st}.json").read_text())
        pts = [r["e"] for r in R["pairs"] if "p2" in r]
        if pts:
            jobs.append(dict(stem=st, image=R["image"], shape=R["shape"], points=pts))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "step_jobs.json").write_text(json.dumps(jobs))
    n = max(1, min(a.workers, int(os.environ.get("CPU_CAP", "1"))))
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")} | dict(
        CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    subprocess.run([str(SRC.CODEBASE / "edges" / ".venv" / "bin" / "python"), str(Path(__file__).resolve().parent / "phase8h_step.py"),
                    str(OUT / "step_jobs.json"), str(OUT / "step_out.json"), str(n)], check=True, env=env)
    st_out = json.loads((OUT / "step_out.json").read_text())
    for _, st in SRC.jobs_42() + SRC.jobs_38():
        if st not in st_out:
            continue
        R = json.loads((REC / f"{st}.json").read_text())
        it = iter(st_out[st])
        for r in R["pairs"]:
            if "p2" in r:
                r["p2"]["s8"], r["p2"]["s16"], r["p2"]["s32"] = next(it)
        (REC / f"{st}.json").write_text(json.dumps(R, default=float))
    print(json.dumps(dict(n=len(res), pairs=sum(r["n"] for r in res), p4=sum(r["n_p4"] for r in res), p3=sum(r["n_p3"] for r in res),
                          p2=sum(r["n_p2"] for r in res))))


# ---------------------------------------------------------------- shared reporting
def records():
    return [json.loads((REC / f"{st}.json").read_text()) for _, st in SRC.jobs_42() + SRC.jobs_38()]


def share(R, den, num, weighted=True):
    if not R:
        return dict(value=float("nan"), ci95=[float("nan")] * 2, num=0.0, den=0.0, n_num=0, n_den=0)
    A = np.array([[sum((r["w4"] if weighted else 1.0) * bool(num(r)) for r in x["pairs"] if den(r)),
                   sum((r["w4"] if weighted else 1.0) for r in x["pairs"] if den(r))] for x in R], float)
    idx = HA.boot_index(len(R))
    return dict(value=HA._ratio(A), ci95=HA.ci(HA._ratio(A, idx)), num=float(A[:, 0].sum()), den=float(A[:, 1].sum()),
                n_num=int(sum(1 for x in R for r in x["pairs"] if den(r) and num(r))), n_den=int(sum(1 for x in R for r in x["pairs"] if den(r))))


def fmt(d, nd=3):
    return f"{d['value']:.{nd}f} [{d['ci95'][0]:.{nd}f}, {d['ci95'][1]:.{nd}f}]" if d["den"] else "—"


def tally(R, sel, key):
    """{class: {n, w}} over the selected pairs, plus totals, split by m class and glossy."""
    out = {}
    for x in R:
        for r in x["pairs"]:
            if not sel(r):
                continue
            k = key(r)
            for grp in ("all", f"cls:{r['cls']}", "glossy" if x["glossy"] else "non-glossy"):
                e = out.setdefault(grp, {}).setdefault(k, dict(n=0, w=0.0))
                e["n"] += 1
                e["w"] += r["w4"]
    return out


def table(T, classes, groups, L, title):
    L += [f"**{title}** (count / weight; weight share in brackets)", "", "| group | " + " | ".join(classes) + " | total |", "|" + "---|" * (len(classes) + 2)]
    for gname in groups:
        e = T.get(gname, {})
        tw = sum(v["w"] for v in e.values())
        tn = sum(v["n"] for v in e.values())
        L.append(f"| {gname} | " + " | ".join(f"{e.get(c, dict(n=0))['n']} / {e.get(c, dict(w=0.0))['w']:.1f} ({e.get(c, dict(w=0.0))['w'] / max(tw, 1e-12):.2f})"
                                               for c in classes) + f" | {tn} / {tw:.1f} |")
    L.append("")


def save(name, S, L):
    txt = json.dumps(S, indent=1, default=float)
    (OUT / f"{name}.json").write_text(txt)
    L.insert(1, "")
    L.insert(2, f"{name}.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`.")
    (OUT / f"{name}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


GROUPS = ("all", "cls:lightness", "cls:chromatic", "glossy", "non-glossy")


# ---------------------------------------------------------------- Part 4
def t_val5():
    """The threshold whose validated edge-level shadow FPR is 5% (Phase 8g Part 2's classifier and weights)."""
    from edge_pipeline import shadow_score as SS
    R = [json.loads((G8 / f"{st}.json").read_text()) for _, st in SRC.jobs_42() + SRC.jobs_38()]
    tr, va = [x for x in R if x["split"] == "train"], [x for x in R if x["split"] == "val"]
    feat = {x["stem"]: dict(zip(x["contours"]["ids"], x["contours"]["feats"])) for x in R}
    pe = lambda xs, sel: [(x["stem"], r) for x in xs for r in x["pairs"] if r["cid"] and sel(r) and r["clogit"] is not None]
    P1 = pe(tr, lambda r: True)
    V = SS.raw_matrix([feat[s][r["cid"]] for s, r in P1] + [f for x in tr for f in x["contours"]["feats"]])
    y = np.r_[np.ones(len(P1)), np.zeros(len(V) - len(P1))]
    m = SS.fit("lr", V, y)
    wf = lambda items: np.exp(-SS.score(m, SS.raw_matrix([feat[s][r["cid"]] for s, r in items])))
    Itr, Iva = pe(tr, lambda r: r["type"] == "i"), pe(va, lambda r: r["type"] == "i")
    clip = float(np.quantile(wf(Itr), 0.99))
    wq = lambda items, f: (lambda w_, s_: s_[np.argsort(s_)][np.searchsorted(np.cumsum(w_[np.argsort(s_)]) / w_.sum(), 1 - f)])(
        np.minimum(wf(items), clip), np.array([r["clogit"] for _, r in items]))
    tr5, va5 = float(wq(Itr, 0.05)), float(wq(Iva, 0.05))
    return dict(t_val5=va5, t_train5_check=tr5, t_train5_8g=json.loads((SRC.OUT / "phase8g" / "part2.json").read_text())["thresholds_weighted"]["0.05"], n_val=len(Iva))


def cmd_part4(a):
    R = records()
    tv = t_val5()
    sel = lambda r: "p4" in r
    S = dict(t=tv, per_set={})
    L = ["# Phase 8h Part 4: what the relaxed material edges are", "",
         "Relaxed m pairs = counted in the pass/fail confusion (merged band), illum_only_regions_v1. Classes: A misclassified own edge, "
         "B H35-SB release, C collateral, D offset, E other (METRICS.md).", "",
         f"Threshold at a validated 5% edge-level shadow FPR: {tv['t_val5']:.3f} (log-odds; {tv['n_val']} val shadow pairs). "
         f"Check: the train 5% threshold recomputed {tv['t_train5_check']:.3f} vs Phase 8g {tv['t_train5_8g']:.3f}."]
    CL = ["A", "B", "C", "D", "E"]
    for k, RR in sets_of(R).items():
        T = tally(RR, sel, lambda r: r["p4"]["cls"])
        sub = tally(RR, sel, lambda r: f"{r['p4']['cls']}:{r['p4']['sub']}")["all"]
        A = [r for x in RR for r in x["pairs"] if sel(r) and r["p4"]["cls"] == "A"]
        lg = np.array([r["p4"]["logit"] for r in A if r["p4"]["logit"] is not None])
        Ae = dict(n=len(A), w=float(sum(r["w4"] for r in A)), n_scored=int(len(lg)),
                  q=[float(v) for v in np.quantile(lg, [0.1, 0.25, 0.5, 0.75, 0.9])] if len(lg) else [],
                  flagged_n=int((lg >= tv["t_val5"]).sum()), flagged_w=float(sum(r["w4"] for r in A if r["p4"]["logit"] is not None and r["p4"]["logit"] >= tv["t_val5"])))
        n_m = sum(1 for x in RR for r in x["pairs"] if r["type"] == "m")
        S["per_set"][k] = dict(classes=T, sub=sub, A=Ae, n_relaxed=sum(1 for x in RR for r in x["pairs"] if sel(r)), n_m=n_m)
        L += ["", f"## The {k}", "", f"Relaxed m pairs: {S['per_set'][k]['n_relaxed']} of {n_m}.", ""]
        table(T, CL, GROUPS, L, "Classes")
        L += ["Sub-classes (all): " + ", ".join(f"{s} {v['n']} / {v['w']:.1f}" for s, v in sorted(sub.items())), "",
              f"Class A: {Ae['n']} pairs (weight {Ae['w']:.1f}); {Ae['n_scored']} on a scored contour; score quantiles 10/25/50/75/90% = "
              + ", ".join(f"{v:.2f}" for v in Ae["q"]) + f"; flagged at the validated 5% threshold: {Ae['flagged_n']} pairs (weight {Ae['flagged_w']:.1f})."]
    save("part4", S, L)


# ---------------------------------------------------------------- Part 5
def cmd_part5(a):
    R = records()
    S = dict(per_set={})
    L = ["# Phase 8h Part 5: geometry as a complement to the detectors", "",
         "Coincidence: a channel pixel within 3 px of the pair's edge point. Crossing (Phase 8g's definition): the segment within 2 px."]
    groups = {"(a) m, no material evidence within 3 px": lambda r: r["type"] == "m" and not r["mat_near3"],
              "(b) missed shadow": lambda r: r["type"] == "i" and not r["wrel"],
              "(c) no-step shadow": lambda r: r["type"] == "i" and r["nostep"],
              "(c) no-step m": lambda r: r["type"] == "m" and r["nostep"]}
    for c_ in "ABCDE":
        groups[f"(d) relaxed m, class {c_}"] = lambda r, c_=c_: "p4" in r and r["p4"]["cls"] == c_
    types = (("m lightness", lambda r: r["type"] == "m" and r["cls"] == "lightness"), ("m chromatic", lambda r: r["type"] == "m" and r["cls"] == "chromatic"),
             ("m other class", lambda r: r["type"] == "m" and r["cls"] not in ("lightness", "chromatic")), ("b", lambda r: r["type"] == "b"),
             ("i", lambda r: r["type"] == "i"), ("others", lambda r: r["type"] not in ("m", "b", "i")))
    for k, RR in sets_of(R).items():
        E = {}
        L += ["", f"## The {k}"]
        for chn in CHANNELS:
            co = lambda r, chn=chn: r["coinc"][chn]
            e = dict(misses={g: share(RR, f, co) for g, f in groups.items()},
                     types_coinc={nm: dict(n=sum(1 for x in RR for r in x["pairs"] if f(r) and co(r)), w=float(sum(r["w4"] for x in RR for r in x["pairs"] if f(r) and co(r)))) for nm, f in types},
                     types_cross={nm: dict(n=sum(1 for x in RR for r in x["pairs"] if f(r) and r["cross"][chn]), w=float(sum(r["w4"] for x in RR for r in x["pairs"] if f(r) and r["cross"][chn]))) for nm, f in types})
            tw = lambda f: float(sum(r["w4"] for x in RR for r in x["pairs"] if f(r)))
            tn = lambda f: sum(1 for x in RR for r in x["pairs"] if f(r))
            mat_add = lambda r: groups["(a) m, no material evidence within 3 px"](r) and co(r)
            mat_harm = lambda r: r["type"] == "i" and co(r)
            mat_harm_rel = lambda r: r["type"] == "i" and r["wrel"] and co(r)
            ill_add = lambda r: r["type"] == "i" and not r["wrel"] and co(r)
            ill_harm = lambda r: r["type"] == "m" and not r["wrel_long"] and co(r)
            e["as_material"] = dict(added=dict(n=tn(mat_add), w=tw(mat_add)), shadows_marked=dict(n=tn(mat_harm), w=tw(mat_harm)),
                                    relaxed_shadows_lost=dict(n=tn(mat_harm_rel), w=tw(mat_harm_rel)))
            e["as_illumination"] = dict(added=dict(n=tn(ill_add), w=tw(ill_add)), m_newly_relaxed=dict(n=tn(ill_harm), w=tw(ill_harm)))
            E[chn] = e
            L += ["", f"### {chn}", "", "| detector miss | share coinciding, weighted [CI] | count |", "|---|---|---|"]
            for gname, d in e["misses"].items():
                L.append(f"| {gname} | {fmt(d)} | {d['n_num']} / {d['n_den']} |")
            L += ["", "| pair type | coinciding (count / weight) | crossing (count / weight) |", "|---|---|---|"]
            for nm, _ in types:
                L.append(f"| {nm} | {e['types_coinc'][nm]['n']} / {e['types_coinc'][nm]['w']:.1f} | {e['types_cross'][nm]['n']} / {e['types_cross'][nm]['w']:.1f} |")
            m_, i_ = e["as_material"], e["as_illumination"]
            L += ["", f"- As material evidence: adds {m_['added']['n']} undetected m pairs (weight {m_['added']['w']:.1f}); marks {m_['shadows_marked']['n']} "
                  f"shadow pairs as material (weight {m_['shadows_marked']['w']:.1f}), of which {m_['relaxed_shadows_lost']['n']} now relaxed would be lost "
                  f"(weight {m_['relaxed_shadows_lost']['w']:.1f}).",
                  f"- As an illumination candidate: adds {i_['added']['n']} missed shadow pairs (weight {i_['added']['w']:.1f}); newly relaxes "
                  f"{i_['m_newly_relaxed']['n']} m pairs (weight {i_['m_newly_relaxed']['w']:.1f})."]
        S["per_set"][k] = E
    save("part5", S, L)


# ---------------------------------------------------------------- Part 3
def cmd_part3(a):
    R = records()
    sel = lambda r: "p3" in r
    S, L = dict(per_set={}), ["# Phase 8h Part 3: why shadows are missed (glossy vs non-glossy)", "", "Missed = an i pair with no zone pixel w < 0.5 (merged band)."]
    CL = ["no_step", "switched_off", "relaxed_below", "other"]
    RS = ["untouched", "piece_survived", "fit_failed", "D_ge_2", "cos_lt_0.5"]
    for k, RR in sets_of(R).items():
        T = tally(RR, sel, lambda r: r["p3"]["cls"])
        Rz = tally(RR, lambda r: sel(r) and r["p3"]["cls"] == "switched_off", lambda r: r["p3"]["reason"])
        Cn = tally(RR, lambda r: sel(r) and r["p3"]["cls"] == "switched_off", lambda r: "candidate" if r["p3"]["h35_candidate"] else "not a candidate")
        rate = dict(glossy=share([x for x in RR if x["glossy"]], lambda r: r["type"] == "i", lambda r: not r["wrel"]),
                    non_glossy=share([x for x in RR if not x["glossy"]], lambda r: r["type"] == "i", lambda r: not r["wrel"]))
        S["per_set"][k] = dict(classes=T, reasons=Rz, candidate=Cn, miss_rate=rate)
        L += ["", f"## The {k}", "", f"Missed-shadow rate: glossy {fmt(rate['glossy'])}, non-glossy {fmt(rate['non_glossy'])}.", ""]
        table(T, CL, ("all", "glossy", "non-glossy"), L, "Classes")
        table(Cn, ["candidate", "not a candidate"], ("all", "glossy", "non-glossy"), L, "Switched off: was any suppressing pixel an H35-SB candidate")
        table(Rz, RS, ("all", "glossy", "non-glossy"), L, "Switched off: main reason the suppressing material stayed")
    save("part3", S, L)


# ---------------------------------------------------------------- Part 2
def cmd_part2(a):
    R = records()
    sel = lambda r: "p2" in r

    def cls(r):
        p = r["p2"]
        if max(p["s16"], p["s32"]) >= LN14:
            return "wide_penumbra"
        if np.isfinite(p["darkening"]) and abs(p["darkening"]) < LN14:
            return "shallow"
        if 3.0 <= r["d_step"] <= 8.0:
            return "offset"
        if p["concave"]:
            return "concavity"
        return "other"
    flags = dict(wide_penumbra=lambda r: max(r["p2"]["s16"], r["p2"]["s32"]) >= LN14, shallow=lambda r: np.isfinite(r["p2"]["darkening"]) and abs(r["p2"]["darkening"]) < LN14,
                 offset=lambda r: 3.0 <= r["d_step"] <= 8.0, concavity=lambda r: r["p2"]["concave"])
    S, L = dict(per_set={}), ["# Phase 8h Part 2: what no-step shadow pairs look like", "",
                              "No step response = no step.raw pixel within 3 px of the edge point. Step responses: the detector's step test (log units; acceptance ln 1.4 = 0.336)."]
    CL = ["wide_penumbra", "shallow", "offset", "concavity", "other"]
    for k, RR in sets_of(R).items():
        P = [r for x in RR for r in x["pairs"] if sel(r)]
        T = tally(RR, sel, cls)
        q = lambda v: [float(x) for x in np.nanquantile(np.array(v, float), [0.1, 0.25, 0.5, 0.75, 0.9])] if len(v) else []
        desc = dict(darkening=q([r["p2"]["darkening"] for r in P]), s8=q([r["p2"]["s8"] for r in P]), s16=q([r["p2"]["s16"] for r in P]),
                    s32=q([r["p2"]["s32"] for r in P]), d_step=q([min(r["d_step"], 1e6) for r in P]), kappa_over_p90=q([r["p2"]["kappa"] / r["p2"]["k90"] for r in P if r["p2"]["k90"] > 0]))
        fl = {f: dict(n=sum(1 for r in P if fn(r)), w=float(sum(r["w4"] for r in P if fn(r)))) for f, fn in flags.items()}
        S["per_set"][k] = dict(n=len(P), w=float(sum(r["w4"] for r in P)), classes=T, describe=desc, flags=fl)
        L += ["", f"## The {k}", "", f"No-step shadow pairs: {len(P)} (weight {S['per_set'][k]['w']:.1f}).", ""]
        table(T, CL, ("all", "glossy", "non-glossy"), L, "Classes (first match)")
        L += ["Each flag on its own: " + ", ".join(f"{f} {v['n']} / {v['w']:.1f}" for f, v in fl.items()), "",
              "| quantity | 10% | 25% | 50% | 75% | 90% |", "|---|---|---|---|---|---|"]
        for nm, lab in (("darkening", "darkening along n"), ("s8", "step response σ 8"), ("s16", "σ 16"), ("s32", "σ 32"),
                        ("d_step", "distance to the nearest step pixel (px)"), ("kappa_over_p90", "concavity / image 90th percentile")):
            L.append(f"| {lab} | " + " | ".join(f"{v:.3f}" for v in desc[nm]) + " |")
    save("part2", S, L)


# ---------------------------------------------------------------- Part 1
def cmd_part1(a):
    import cv2
    SRC.ie_path()
    import common as C
    from edge_pipeline import adapters as AD
    R = records()
    TL = labels()
    S, L = dict(per_set={}, pairs=[]), ["# Phase 8h Part 1: shadow pairs crossing occlusion edges", "",
                                        "Distance along the segment from the occlusion crossing nearest edge_pos to edge_pos; at the edge = ≤ 3 px."]
    crops, labs = [], []
    for k, RR in sets_of(R).items():
        P = [(x, r) for x in RR for r in x["pairs"] if r["type"] == "i" and r["cross"]["occlusion"]]
        at = [(x, r) for x, r in P if r["occl_dist"] <= 3.0]
        S["per_set"][k] = dict(n=len(P), w=float(sum(r["w4"] for _, r in P)), at_edge=dict(n=len(at), w=float(sum(r["w4"] for _, r in at))),
                               dist=[float(r["occl_dist"]) for _, r in P])
        L += ["", f"## The {k}", "", f"Shadow pairs crossing: {len(P)} (weight {S['per_set'][k]['w']:.1f}); at the edge (≤ 3 px): {len(at)} "
              f"(weight {S['per_set'][k]['at_edge']['w']:.1f}); elsewhere on the segment: {len(P) - len(at)}.", "",
              "| stem | t | edge point (row, col) | distance (px) | class | relaxed now |", "|---|---|---|---|---|---|"]
        for x, r in sorted(P, key=lambda xr: (xr[0]["stem"], xr[1]["t"])):
            c_ = "at the edge" if r["occl_dist"] <= 3.0 else "elsewhere"
            L.append(f"| {x['stem']} | {r['t']} | ({r['e'][0]:.0f}, {r['e'][1]:.0f}) | {r['occl_dist']:.1f} | {c_} | {r['wrel']} |")
            S["pairs"].append(dict(set=x["set"], stem=x["stem"], t=r["t"], e=r["e"], dist=r["occl_dist"], cls=c_))
            # crop
            ev, _, _ = AD.load(x["set"], x["stem"])
            img = C.load_rgb(AD.image_inputs(x["set"], x["stem"])["image"]).astype(np.float64)
            H, W = img.shape[:2]
            lg = np.log(np.maximum(img, 1.0))
            lo, hi = np.percentile(lg, [1, 99])
            vis = np.clip((lg - lo) / max(hi - lo, 1e-9), 0, 1)
            vis = (vis[..., ::-1] * 255).astype(np.uint8).copy()          # RGB -> BGR for cv2
            occ = up(ev.get("geom.depth_edge_mask").astype(bool), H, W)
            vis[occ] = (0.5 * vis[occ] + 0.5 * np.array([255, 0, 255])).astype(np.uint8)
            pr_ = next(pp for pp in TL[(x["set"], x["stem"])] if pp["t"] == r["t"])["q"]
            a_ = (int(round(float(pr_["a_col"]))), int(round(float(pr_["a_row"]))))
            b_ = (int(round(float(pr_["b_col"]))), int(round(float(pr_["b_row"]))))
            cv2.line(vis, a_, b_, (0, 255, 255), 1)
            cv2.circle(vis, (int(round(r["e"][1])), int(round(r["e"][0]))), 3, (0, 255, 0), 1)
            cy, cx = int(round(r["e"][0])), int(round(r["e"][1]))
            pad = cv2.copyMakeBorder(vis, 48, 48, 48, 48, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            crop = pad[cy:cy + 96, cx:cx + 96]
            crop = cv2.resize(crop, (192, 192), interpolation=cv2.INTER_NEAREST)
            cv2.putText(crop, f"{x['stem'][:18]}", (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
            cv2.putText(crop, f"({cy},{cx}) d={r['occl_dist']:.1f}", (2, 186), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
            crops.append(crop)
    if crops:
        n = len(crops)
        cols = 6
        rows = (n + cols - 1) // cols
        sheet = np.zeros((rows * 194, cols * 194, 3), np.uint8)
        for i, cimg in enumerate(crops):
            y0, x0 = (i // cols) * 194, (i % cols) * 194
            sheet[y0:y0 + 192, x0:x0 + 192] = cimg
        cv2.imwrite(str(OUT / "part1_contact_sheet.png"), sheet)
        L += ["", f"Contact sheet: outputs/phase8h/part1_contact_sheet.png ({n} crops, 6 per row, in the table order: the 42 then the 38). "
              "Overlay: magenta = occlusion mask, yellow = the pair's segment, green circle = the edge point."]
    save("part1", S, L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("collect")
    p.add_argument("--workers", type=int, default=24)
    for n in ("part4", "part5", "part3", "part2", "part1"):
        sub.add_parser(n)
    a = ap.parse_args()
    dict(collect=cmd_collect, part4=cmd_part4, part5=cmd_part5, part3=cmd_part3, part2=cmd_part2, part1=cmd_part1)[a.cmd](a)


if __name__ == "__main__":
    main()
