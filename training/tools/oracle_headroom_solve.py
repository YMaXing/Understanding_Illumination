#!/usr/bin/env python3
"""Detection headroom oracle (METRICS.md "Detection headroom oracle on the frozen method", addendum 1): solves, grading,
coverage and comparisons. Train images only.

    taskset -c 0-3 training/run.sh   tools/oracle_headroom_solve.py solve --arm ARM [--stems ...]    # torch env, GPU
    taskset -c 0-3 training/grade.sh tools/oracle_headroom_solve.py grade --arm ARM                 # grader env
    taskset -c 0-3 training/grade.sh tools/oracle_headroom_solve.py coverage                        # step 2 (+ smoke pick)
    taskset -c 0-3 training/grade.sh tools/oracle_headroom_solve.py compare --arms A B ... [--stems ...] --tag T

Arms: frozen (configuration 3's bundle, solved fresh), snapshot (configuration 3's 20k snapshot; graded only),
oracle_all / oracle_clutter / oracle_non_clutter / s1split / s1split_merger (edge_pipeline/outputs/oracle_headroom/bundles),
relax (configuration 3's bundle with the relaxation-decision w, edge_pipeline/outputs/oracle_headroom/relax).
Solver: an_bg, q 0.95, λ_m 1, δ 1e-4, η 1e-6, s 0.25, tolerance pd_solver.TOL, cap 20,000, no alternation.
"""

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402

OUT = CM.OUT / "oracle_headroom"
EOUT = CM.EDGE / "outputs" / "oracle_headroom"
C3B = CM.EDGE / "outputs" / "phase7m" / "bundles" / "illum_only_regions_v3_soft_b4_g0.5"
SNAP = CM.OUT / "phase7m" / "M" / "iters_cfg3" / "cap_20000"
LABELS = CM.EDGE / "data" / "labels" / "contours_8j_labels_yueren_2026-11-30.csv"
CAP = 20000
TS, T0 = 0.30, 0.10
TAUS = [T0, TS]
G3 = np.ones(3) / np.sqrt(3)
BUNDLE_ARMS = ("oracle_all", "oracle_clutter", "oracle_non_clutter", "s1split", "s1split_merger", "pb_veto", "pb_marker", "pb_both")


def stems48():
    with open(LABELS, newline="") as f:
        s = sorted({r["stem"] for r in csv.DictReader(f)})
    for x in s:
        CM.assert_allowed(x)
    tr = set(CM.stems("train"))
    if not set(s) <= tr:
        raise SystemExit("a labelled image is not a train image")
    return s


def bundle_dir(arm):
    if arm in ("sam_tb", "sam_notb"):
        return CM.EDGE / "outputs" / "sam_regions" / "bundles" / "sam"
    if arm in ("soft_b50", "soft_b75", "soft_b90", "soft_bstar", "soft_b95", "lg_tJ", "lg_t85"):
        return CM.EDGE / "outputs" / "sam_regions" / "bundles" / arm
    if arm in ("pd_isolate",):
        return EOUT / "bundles" / "pb_both"
    if arm in ("pd_nomerge", "pd_rangesplit", "pd_largeanchor", "pe_norelax", "pe_median", "pe_both", "pf_tb_frozen", "pf_tb_range"):
        return C3B
    if arm == "pc_unrelax":
        return EOUT / "bundles" / "pb_both"
    return C3B if arm in ("frozen", "relax") else EOUT / "bundles" / arm


def x_dir(arm):
    return SNAP if arm == "snapshot" else OUT / "runs" / arm


def loss_inputs(arm, stem):
    import phase7m_L as ML
    R = ML.read(bundle_dir(arm), stem)
    w = R["w"]
    if arm == "relax":
        w = np.load(EOUT / "relax" / f"{stem}.npz")["w"]
    if arm == "pc_unrelax":
        w = np.load(OUT / "unrelax" / f"{stem}.npz")["w"]
    if arm in ("pe_norelax", "pe_both"):
        w = np.ones_like(w)
    if arm == "pd_largeanchor":
        small = np.load(OUT / "regions_partd" / arm / f"{stem}.npz")["small_units"]
        return dict(w=w, n=R["n"], regions=R["regions"], eligible=ML.eligible(R["masks"]) & ~small, content_hash=R["content_hash"])
    if arm in ("pd_isolate", "pd_nomerge", "pd_rangesplit", "pf_tb_range"):
        src = "pd_rangesplit" if arm == "pf_tb_range" else arm
        regions = np.load(OUT / "regions_partd" / src / f"{stem}.npz")["regions"].astype(np.int64)
        return dict(w=w, n=R["n"], regions=regions, eligible=ML.eligible(R["masks"]), content_hash=R["content_hash"])
    return dict(w=w, n=R["n"], regions=R["regions"], eligible=ML.eligible(R["masks"]), content_hash=R["content_hash"])


def apply_tiebreak(P, regions):
    """Part F: every link whose two pixels lie in different regions gets weight 1; then the constructor's own derived
    quantities (pd_param.py:58, 70-71, 77, 79-82) are recomputed. Returns the count of links changed."""
    import torch
    reg = torch.as_tensor(regions, dtype=torch.int64, device=P.wx.device)
    cx = reg[:, 1:] != reg[:, :-1]
    cy = reg[1:, :] != reg[:-1, :]
    changed = int(((P.wx < 1) & cx).sum().item() + ((P.wy < 1) & cy).sum().item())
    one = torch.ones((), dtype=P.wx.dtype, device=P.wx.device)
    P.wx = torch.where(cx, one, P.wx)
    P.wy = torch.where(cy, one, P.wy)
    P.Wsum = float(max((P.wx.sum() + P.wy.sum()).item(), 1.0))
    P.ax = P.N * P.wx / P.Wsum
    P.ay = P.N * P.wy / P.Wsum
    P.kq = 2.0 * P.N * P.delta / P.Wsum
    wmax = float(torch.maximum(P.wx.max(), P.wy.max()).item())
    b2 = P.basis_norm2()
    P.L_f = P.kq * wmax * 8 * b2 + P.ke * (1.0 if P.eta_on == "coef" else max(b2, 1.0))
    return dict(links_changed=changed, cross_links=int(cx.sum().item() + cy.sum().item()))


def cmd_solve(a):
    import torch
    from training import pd_fast as PF
    from training import pd_param as PP
    from training import pd_solver as PD
    from phase7l_runs import DELTA, ETA, Q, S
    arm = a.arm
    if arm == "snapshot":
        raise SystemExit("the snapshot is not solved")
    if arm in BUNDLE_ARMS:
        B = json.loads((EOUT / "bundles.json").read_text())["summary"]
        if not B.get(arm, {}).get("pass"):
            raise SystemExit(f"{arm}: bundle gate has not passed")
    if arm == "relax" and not json.loads((EOUT / "relax.json").read_text())["gate"]:
        raise SystemExit("relax: the w reproduction gate has not passed")
    stems = a.stems or stems48()
    d = x_dir(arm)
    d.mkdir(parents=True, exist_ok=True)
    if a.rpad:
        PD.R_PAD = int(a.rpad)                    # diagnostic arms with many regions only: padding is inert (pd_solver.padded_data)
    torch.manual_seed(0)
    env = CM.env_record("torch")
    for k, stem in enumerate(stems):
        if (d / f"{stem}.json").exists():
            continue
        li = loss_inputs(arm, stem)
        q_arm = 0.5 if arm in ("pe_median", "pe_both") else Q
        args = (CM.log_I(stem).transpose(2, 0, 1), li["n"].transpose(2, 0, 1), li["w"], li["regions"], li["eligible"], q_arm, 1.0, DELTA, ETA)
        Pf = PP.ParamProblem(*args, kind="an_bg", device="cuda", dtype=torch.float32)
        Pg = Pp = PP.ParamProblem(*args, kind="an_bg", device="cuda")
        tb = None
        if arm in ("pf_tb_frozen", "pf_tb_range", "sam_tb"):
            tb = apply_tiebreak(Pf, li["regions"])
            apply_tiebreak(Pg, li["regions"])
        t0 = time.time()
        r = PF.solve("an_bg", Pf, Pg, Pp, li["regions"], s=S, tol=PD.TOL, cap=CAP, alt_every=None, snap=None)
        rec = dict(stem=stem, arm=arm, cap=CAP, it=r["it"], converged=r["converged"], gap_rel=r["gap"]["rel"], seconds=r["seconds"],
                   wall=time.time() - t0, content_hash=li["content_hash"], r_pad=PD.R_PAD, q=q_arm, tiebreak=tb, w_sha256=hashlib.sha256(np.ascontiguousarray(li["w"]).tobytes()).hexdigest(), env=env)
        np.savez_compressed(d / f"{stem}.npz", x=r["x"].float().cpu().numpy(), c=(r["ct"] * Pg.isq[:, None]).float().cpu().numpy())
        (d / f"{stem}.json").write_text(json.dumps(rec, indent=1, default=float))
        print(k + 1, len(stems), arm, stem, "it", r["it"], "gap %.2e" % r["gap"]["rel"], "%.0fs" % rec["wall"], flush=True)
        del Pf, Pg, Pp
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- grading
def cmd_grade(a):
    import phase7l as P7
    import phase7m_L as ML
    arm = a.arm
    d = x_dir(arm)
    if a.val:
        pool = set(CM.stems("val"))
    elif a.all60 or a.stems:
        pool = set(CM.stems("train"))
    else:
        pool = set(stems48())
    stems = sorted(p.stem for p in d.glob("*.npz") if p.stem in pool)
    if a.stems:
        stems = [s for s in stems if s in set(a.stems)]
    g = P7.grader("val" if a.val else "train", TAUS, images=stems)
    P = {}
    for s in g.stems:
        x = np.load(d / f"{s}.npz")["x"].astype(np.float64)
        n = ML.read(bundle_dir("frozen" if arm == "snapshot" else arm), s)["n"].astype(np.float64)
        P[s] = g.log_I[s] - (x[0][..., None] * n + x[1][..., None] * G3)
    res = g.grade(P)
    rows = []
    for p in res["pairs"]:
        r = p["rec"]
        if r["used_in_loss"]:
            continue
        J = {f"{t:.2f}": P7.J(p, t) for t in TAUS}
        rows.append(dict(id=r["id"], image=r["image"], kind=r["kind"], ax=r["ax"], ay=r["ay"], bx=r["bx"], by=r["by"], ar=r["ar"], br=r["br"], nI=r["nI"], nL=r["nL"], nR=r["nR"], alpha=r["alpha"],
                         **{f"elig_{k}": not J[k]["exclusions"] for k in J},
                         **{f"fail_{k}": bool(not J[k]["exclusions"] and not J[k]["pass_wide"]) for k in J},
                         **{f"bin_{k}": J[k].get("bin_wide") for k in J}))
    (OUT / "rows").mkdir(parents=True, exist_ok=True)
    (OUT / "rows" / f"{arm}{'_60' if a.all60 else '_val' if a.val else ''}{a.suffix}.json").write_text(json.dumps(dict(arm=arm, stems=g.stems, rows=rows)))
    print(arm, len(g.stems), "images", len(rows), "pairs")


def load_rows(arm):
    return json.loads((OUT / "rows" / f"{arm}.json").read_text())


# ---------------------------------------------------------------- coverage (step 2)
def crossing(r, M):
    a = np.array([r["ay"], r["ax"]], float)
    b = np.array([r["by"], r["bx"]], float)
    L = float(np.linalg.norm(b - a))
    t = np.arange(0, L + 1e-9, 0.5)
    p = np.rint(a[None] + t[:, None] * (b - a)[None] / max(L, 1e-9)).astype(int)
    H, W = M["clutter"].shape
    p[:, 0] = np.clip(p[:, 0], 0, H - 1)
    p[:, 1] = np.clip(p[:, 1], 0, W - 1)
    hc = bool(M["clutter"][p[:, 0], p[:, 1]].any())
    hn = bool(M["non_clutter"][p[:, 0], p[:, 1]].any())
    return "both" if hc and hn else "clutter" if hc else "non_clutter" if hn else None


def masks():
    return {s: dict(np.load(EOUT / "masks" / f"{s}.npz")) for s in stems48() if (EOUT / "masks" / f"{s}.npz").exists()}


def annotate(rows, M):
    for r in rows:
        r["cross"] = crossing(r, M[r["image"]]) if r["image"] in M else None
    return rows


def cmd_coverage(a):
    M = masks()
    R = annotate(load_rows(a.ref)["rows"], M)
    tab = {}
    for r in R:
        if r["cross"] is None:
            continue
        k = (r["kind"], r["cross"], "fail" if r["fail_0.30"] else "pass" if r["elig_0.30"] else "ineligible")
        tab[" | ".join(k)] = tab.get(" | ".join(k), 0) + 1
    crossed_fail_m = Counter(r["image"] for r in R if r["kind"] == "m" and r["cross"] and r["fail_0.30"])
    n_cfm = sum(crossed_fail_m.values())
    pick = [s for s, _ in sorted(crossed_fail_m.items(), key=lambda kv: (-kv[1], kv[0]))[:3]]
    out = dict(ref=a.ref, table=dict(sorted(tab.items())), crossed_failing_m=n_cfm,
               crossed_failing_m_by_bin={b: sum(1 for r in R if r["kind"] == "m" and r["cross"] == b and r["fail_0.30"]) for b in ("clutter", "non_clutter", "both")},
               per_image=dict(crossed_fail_m), smoke_pick=pick, stop=n_cfm < 10)
    (OUT / f"coverage_{a.ref}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


# ---------------------------------------------------------------- comparisons
def rates(rows, kind, t, sel=lambda r: True):
    e = [r for r in rows if r["kind"] == kind and r[f"elig_{t}"] and sel(r)]
    return (sum(r[f"fail_{t}"] for r in e) / len(e)) if e else float("nan"), len(e)


def split_of(rows, t, sel=lambda r: True):
    return (rates(rows, "i", t, sel)[0] + rates(rows, "m", t, sel)[0]) / 2


def full_leaks(rows, sel=lambda r: True):
    return {r["id"] for r in rows if r["kind"] == "m" and r["fail_0.30"] and r["bin_0.30"] == "full_leak" and sel(r)}


def paired(rA, rB, images, t, sel=lambda r: True):
    import sweep_grade as SG
    f = lambda rows: [dict(image=r["image"], kind=r["kind"], eligible=r[f"elig_{t}"], fail=r[f"fail_{t}"]) for r in rows if sel(r)]
    return SG.paired_split_diff(f(rA), f(rB), sorted(images), seed=0, B=2000)


def cmd_compare(a):
    M = masks()
    base = {r["id"]: r for r in annotate(load_rows(a.arms[0])["rows"], M)}
    stems = set(a.stems) if a.stems else set(load_rows(a.arms[0])["stems"])
    out = dict(base=a.arms[0], stems=sorted(stems), arms={})
    B = [r for r in base.values() if r["image"] in stems]
    for arm in a.arms[1:]:
        R = {r["id"]: r for r in annotate(load_rows(arm)["rows"], M)}
        Ar = [R[r["id"]] for r in B]
        per = {}
        for s in sorted(stems):
            fl = {}
            for t in ("0.10", "0.30"):
                for k in ("m", "i"):
                    fl[f"{k}_{t}"] = [dict(id=r["id"], frozen=r[f"fail_{t}"], arm=R[r["id"]][f"fail_{t}"], cross=r["cross"])
                                      for r in B if r["image"] == s and r["kind"] == k and r[f"elig_{t}"] and r[f"fail_{t}"] != R[r["id"]][f"fail_{t}"]]
            fb, fa = full_leaks([r for r in B if r["image"] == s]), full_leaks([r for r in Ar if r["image"] == s])
            img = lambda rows: [r for r in rows if r["image"] == s]
            per[s] = dict(flips={k: len(v) for k, v in fl.items()}, flip_detail=fl, full_leak_fixed=len(fb - fa), full_leak_created=len(fa - fb),
                          ER_m={t: [rates(img(B), "m", t)[0], rates(img(Ar), "m", t)[0]] for t in ("0.10", "0.30")},
                          ER_i={t: [rates(img(B), "i", t)[0], rates(img(Ar), "i", t)[0]] for t in ("0.10", "0.30")},
                          full_leaks=[len(fb), len(fa)])
        tot = dict(m_flips_030=sum(p["flips"]["m_0.30"] for p in per.values()), i_flips_030=sum(p["flips"]["i_0.30"] for p in per.values()),
                   m_flips_010=sum(p["flips"]["m_0.10"] for p in per.values()), i_flips_010=sum(p["flips"]["i_0.10"] for p in per.values()),
                   full_leak_fixed=sum(p["full_leak_fixed"] for p in per.values()), full_leak_created=sum(p["full_leak_created"] for p in per.values()))
        agg = {}
        for nm, sel in (("all", lambda r: True), ("crossed", lambda r: r["cross"] is not None)):
            agg[nm] = {t: dict(ER_m=[rates(B, "m", t, sel), rates(Ar, "m", t, sel)], ER_i=[rates(B, "i", t, sel), rates(Ar, "i", t, sel)],
                               split=[split_of(B, t, sel), split_of(Ar, t, sel)], full_leaks=[len(full_leaks(B, sel)), len(full_leaks(Ar, sel))])
                       for t in ("0.10", "0.30")}
        if a.full:
            for t in (0.10, 0.30):
                agg["all"][f"{t:.2f}"]["paired_split_diff"] = paired(Ar, B, stems, t)
        out["arms"][arm] = dict(total=tot, per_image=per, aggregate=agg)
        print(arm, json.dumps(tot), flush=True)
    (OUT / f"compare_{a.tag}.json").write_text(json.dumps(out, indent=1, default=float))

# ---------------------------------------------------------------- Part A (grader-pair source; DIAGNOSTIC UPPER BOUND)
HEADER = ("DIAGNOSTIC UPPER BOUND: the oracle source is the grader's own annotations, so this can never feed selection "
          "or stand in for a method result.")


def cmd_parta(a):
    R = load_rows("snapshot_60")
    P5 = json.loads((CM.EDGE / "outputs" / "sizing" / "records.json").read_text())
    cls = {(x["stem"], "t=" + str(r["t"])): r["cls"] for x in P5 for r in x["recs"] if r["type"] == "m"}
    set_of = {x["stem"]: ("the 38" if x["set"] == "draw54" else "the 42") for x in P5}
    s48 = set(stems48())
    cat = {}
    part_check = {}
    for s in R["stems"]:
        with np.load(C3B / f"{s}.npz") as z:
            s1, gid, s2 = z["region/s1_units"], z["group_ids"], z["region/s2"]
        pairs = set(zip(gid.ravel().tolist(), s2.ravel().tolist()))
        part_check[s] = len(pairs) == len(np.unique(gid)) == len(np.unique(s2))
        for r in R["rows"]:
            if r["image"] != s or r["kind"] != "m":
                continue
            A, B = (int(r["ay"]), int(r["ax"])), (int(r["by"]), int(r["bx"]))
            cat[r["id"]] = ("s1_internal" if s1[A] == s1[B] else "merger_join" if gid[A] == gid[B] else "not_a_merge")
    rows = [r for r in R["rows"] if r["kind"] == "m"]
    missing = [r["id"] for r in rows if (r["image"], r["id"]) not in cls]
    C3 = ("s1_internal", "merger_join", "not_a_merge")

    def tab(sel):
        out = {}
        for t in ("0.30", "0.10"):
            for state in ("fail", "pass"):
                rr = [r for r in rows if sel(r) and r[f"elig_{t}"] and (r[f"fail_{t}"] == (state == "fail"))]
                n = len(rr)
                out[f"{state}_{t}"] = dict(n=n, **{c: dict(n=sum(cat[r["id"]] == c for r in rr),
                                                          share=(sum(cat[r["id"]] == c for r in rr) / n) if n else None,
                                                          lightness_share=(sum(cat[r["id"]] == c and cls.get((r["image"], r["id"])) == "lightness" for r in rr)
                                                                           / max(sum(cat[r["id"]] == c for r in rr), 1)))
                                                       for c in C3})
        return out
    T = {"all 60": tab(lambda r: True), "the 48": tab(lambda r: r["image"] in s48),
         "the 42 (train)": tab(lambda r: set_of[r["image"]] == "the 42"), "the 38 (train)": tab(lambda r: set_of[r["image"]] == "the 38")}
    f = T["all 60"]["fail_0.30"]
    reach = (f["s1_internal"]["n"] + f["merger_join"]["n"]) / f["n"]
    per_img = Counter(r["image"] for r in rows if r["elig_0.30"] and r["fail_0.30"] and cat[r["id"]] in ("s1_internal", "merger_join"))
    out = dict(header=HEADER, gate=dict(s1_internal_plus_merger_join_share=reach, threshold=0.30, part_b_runs=bool(reach >= 0.30)),
               partition_check=all(part_check.values()), cls_join_missing=len(missing), tables=T,
               targeted_per_image=dict(per_img.most_common()), smoke_pick=[s for s, _ in sorted(per_img.items(), key=lambda kv: (-kv[1], kv[0]))[:3]],
               n_images=len(R["stems"]))
    (OUT / "parta.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(dict(gate=out["gate"], partition_check=out["partition_check"], missing=len(missing), n_images=out["n_images"],
                          smoke_pick=out["smoke_pick"]), indent=1))
    for k, v in T.items():
        for st in ("fail_0.30", "fail_0.10", "pass_0.30", "pass_0.10"):
            x = v[st]
            print(f"{k:16s} {st:10s} n={x['n']:4d} " + " | ".join(f"{c} {x[c]['n']:4d} ({x[c]['share']:.3f}; light {x[c]['lightness_share']:.2f})" for c in C3 if x[c]['share'] is not None))


def cmd_partb_report(a):
    stems = a.stems
    snap = {r["id"]: r for r in load_rows("snapshot_60")["rows"] if r["image"] in set(stems)}
    arms = ("frozen", "pb_veto", "pb_marker", "pb_both")
    R = {arm: {r["id"]: r for r in load_rows(arm)["rows"]} for arm in arms}
    cls = {}
    for s in stems:
        with np.load(C3B / f"{s}.npz") as z:
            s1, gid = z["region/s1_units"], z["group_ids"]
        for r in snap.values():
            if r["image"] == s:
                A, B = (int(r["ay"]), int(r["ax"])), (int(r["by"]), int(r["bx"]))
                cls[r["id"]] = "s1_internal" if s1[A] == s1[B] else "merger_join" if gid[A] == gid[B] else "not_a_merge"
    tgt = [i for i, r in snap.items() if r["kind"] == "m" and r["elig_0.30"] and r["fail_0.30"] and cls[i] in ("s1_internal", "merger_join")]

    def split_img(rows, t):
        e = lambda k: [r for r in rows if r["kind"] == k and r[f"elig_{t}"]]
        er = lambda k: (sum(r[f"fail_{t}"] for r in e(k)) / len(e(k))) if e(k) else float("nan")
        return (er("i") + er("m")) / 2, er("m"), er("i")

    def flips(X, Y, s):
        out = {}
        for t in ("0.10", "0.30"):
            for k in ("m", "i"):
                ids = [i for i, r in X.items() if r["image"] == s and r["kind"] == k and r[f"elig_{t}"] and r[f"fail_{t}"] != Y[i][f"fail_{t}"]]
                out[f"{k}_{t}"] = dict(n=len(ids), fixed=sum(X[i][f"fail_{t}"] and not Y[i][f"fail_{t}"] for i in ids),
                                       broken=sum((not X[i][f"fail_{t}"]) and Y[i][f"fail_{t}"] for i in ids))
        fl = lambda Z: {i for i, r in Z.items() if r["image"] == s and r["kind"] == "m" and r["fail_0.30"] and r["bin_0.30"] == "full_leak"}
        out["full_leak_fixed"], out["full_leak_created"] = len(fl(X) - fl(Y)), len(fl(Y) - fl(X))
        return out
    per = {}
    for s in stems:
        T = [i for i in tgt if snap[i]["image"] == s]
        rec = dict(targeted=dict(n=len(T), s1_internal=sum(cls[i] == "s1_internal" for i in T), merger_join=sum(cls[i] == "merger_join" for i in T)),
                   noise_floor=flips(snap, R["frozen"], s),
                   split={arm: {t: split_img([r for r in R[arm].values() if r["image"] == s], t) for t in ("0.30", "0.10")} for arm in arms})
        rec["split"]["snapshot"] = {t: split_img([r for r in snap.values() if r["image"] == s], t) for t in ("0.30", "0.10")}
        for arm in arms:
            rec[f"targeted_pass_{arm}"] = {c: sum(not R[arm][i]["fail_0.30"] for i in T if cls[i] == c) for c in ("s1_internal", "merger_join")}
        for arm in arms[1:]:
            rec[f"vs_frozen_{arm}"] = flips(R["frozen"], R[arm], s)
        per[s] = rec
    n_s1 = sum(cls[i] == "s1_internal" for i in tgt)
    fix_marker_s1 = sum(not R["pb_marker"][i]["fail_0.30"] for i in tgt if cls[i] == "s1_internal")
    fix_both = sum(not R["pb_both"][i]["fail_0.30"] for i in tgt)
    frozen_pass = sum(not R["frozen"][i]["fail_0.30"] for i in tgt)
    pred = dict(marker_fixes_s1_internal=f"{fix_marker_s1}/{n_s1}", marker_share=fix_marker_s1 / n_s1 if n_s1 else None,
                part1_holds=bool(n_s1 and fix_marker_s1 / n_s1 < 0.25),
                both_fixes_targeted=f"{fix_both}/{len(tgt)}", both_share=fix_both / len(tgt), part2_holds=bool(fix_both / len(tgt) >= 0.5),
                noise_fresh_frozen_passes_targeted=f"{frozen_pass}/{len(tgt)}",
                veto_fixes_targeted=f"{sum(not R['pb_veto'][i]['fail_0.30'] for i in tgt)}/{len(tgt)}")
    pred["prediction_holds"] = bool(pred["part1_holds"] and pred["part2_holds"])
    out = dict(header=HEADER, stems=stems, prediction=pred, per_image=per)
    (OUT / "partb_report.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


# ---------------------------------------------------------------- Part C (DIAGNOSTIC UPPER BOUND)
def band_px(r, shape, tol):
    """Pixels within tol px of the A–B segment (walkthrough.band_pixels' rule, no extension)."""
    a = np.array([r["ay"], r["ax"]], float)
    b = np.array([r["by"], r["bx"]], float)
    L = float(np.linalg.norm(b - a))
    u = (b - a) / max(L, 1e-9)
    H, W = shape
    r0, r1 = int(max(np.floor(min(a[0], b[0]) - tol), 0)), int(min(np.ceil(max(a[0], b[0]) + tol), H - 1))
    c0, c1 = int(max(np.floor(min(a[1], b[1]) - tol), 0)), int(min(np.ceil(max(a[1], b[1]) + tol), W - 1))
    rr, cc = np.mgrid[r0:r1 + 1, c0:c1 + 1]
    rr, cc = rr.ravel(), cc.ravel()
    t = (rr - a[0]) * u[0] + (cc - a[1]) * u[1]
    tc = np.clip(t, 0, L)
    d = np.hypot(rr - a[0] - tc * u[0], cc - a[1] - tc * u[1])
    ok = d <= tol + 1e-9
    return rr[ok], cc[ok]


def seg_samples(r, shape):
    a = np.array([r["ay"], r["ax"]], float)
    b = np.array([r["by"], r["bx"]], float)
    L = float(np.linalg.norm(b - a))
    t = np.arange(0, L + 1e-9, 0.5)
    p = np.rint(a[None] + t[:, None] * (b - a)[None] / max(L, 1e-9)).astype(int)
    p[:, 0] = np.clip(p[:, 0], 0, shape[0] - 1)
    p[:, 1] = np.clip(p[:, 1], 0, shape[1] - 1)
    return p[:, 0], p[:, 1]


def part_a_class(stems):
    snap = {r["id"]: r for r in load_rows("snapshot_60")["rows"] if r["image"] in set(stems)}
    cls = {}
    for s in stems:
        with np.load(C3B / f"{s}.npz") as z:
            s1, gid = z["region/s1_units"], z["group_ids"]
        for r in snap.values():
            if r["image"] == s:
                A, B = (int(r["ay"]), int(r["ax"])), (int(r["by"]), int(r["bx"]))
                cls[r["id"]] = "s1_internal" if s1[A] == s1[B] else "merger_join" if gid[A] == gid[B] else "not_a_merge"
    fail = [i for i, r in snap.items() if r["kind"] == "m" and r["elig_0.30"] and r["fail_0.30"]]
    return snap, cls, fail


def cmd_unrelax_inputs(a):
    snap, cls, fail = part_a_class(a.stems)
    (OUT / "unrelax").mkdir(parents=True, exist_ok=True)
    rec = {}
    for s in a.stems:
        with np.load(EOUT / "bundles" / "pb_both" / f"{s}.npz") as z:
            w = z["w"].copy()
        with np.load(C3B / f"{s}.npz") as z:
            same = bool(z["w"].tobytes() == w.tobytes())
        M = np.zeros(w.shape, bool)
        for i in fail:
            if snap[i]["image"] == s:
                rr, cc = band_px(snap[i], w.shape, 2.0)
                M[rr, cc] = True
        ch = M & (w < 1)
        w2 = w.copy()
        w2[ch] = np.float32(1.0)
        np.savez_compressed(OUT / "unrelax" / f"{s}.npz", w=w2)
        rec[s] = dict(w_equals_configuration_3=same, mask_px=int(M.sum()), px_changed=int(ch.sum()), px_changed_below_half=int((M & (w < 0.5)).sum()))
    (OUT / "unrelax.json").write_text(json.dumps(dict(header=HEADER, images=rec), indent=1))
    print(json.dumps(rec, indent=1))


def cmd_partc_inspect(a):
    import phase7m_L as ML
    snap, cls, fail = part_a_class(a.stems)
    Rf, Rb = {r["id"]: r for r in load_rows("frozen")["rows"]}, {r["id"]: r for r in load_rows("pb_both")["rows"]}
    out = []
    for s in a.stems:
        Bf, Bb = ML.read(C3B, s), ML.read(EOUT / "bundles" / "pb_both", s)
        w, n = Bf["w"], Bf["n"].astype(np.float64)
        H, W = w.shape
        X = {arm: np.load(x_dir(arm) / f"{s}.npz")["x"].astype(np.float64) for arm in ("frozen", "pb_both")}
        logL = {arm: X[arm][0][..., None] * n + X[arm][1][..., None] * G3 for arm in X}
        reg = {"frozen": Bf["regions"], "pb_both": Bb["regions"]}
        island = {}
        for arm, g in reg.items():
            diff = np.zeros((H, W), bool)
            diff[:, 1:] |= g[:, 1:] != g[:, :-1]
            diff[:, :-1] |= g[:, 1:] != g[:, :-1]
            diff[1:, :] |= g[1:, :] != g[:-1, :]
            diff[:-1, :] |= g[1:, :] != g[:-1, :]
            island[arm] = (g, diff)
        relaxed = w < 0.5
        for i in fail:
            r = snap[i]
            if r["image"] != s:
                continue
            rr, cc = band_px(r, (H, W), 2.0)
            sr, sc = seg_samples(r, (H, W))
            rec = dict(id=i, image=s, cls=cls[i], fixed_both=not Rb[i]["fail_0.30"], fixed_frozen=not Rf[i]["fail_0.30"],
                       relaxed_share=float(relaxed[rr, cc].mean()), mean_w=float(w[rr, cc].mean()),
                       nI=Rf[i]["nI"], nL_frozen=Rf[i]["nL"], nL_both=Rb[i]["nL"], alpha_frozen=Rf[i]["alpha"], alpha_both=Rb[i]["alpha"],
                       nL_init=0.0)
            for arm in ("frozen", "pb_both"):
                P = logL[arm][sr, sc]
                inc = np.linalg.norm(np.diff(P, axis=0), axis=1)
                rel = relaxed[sr, sc]
                both_rel, none_rel = rel[1:] & rel[:-1], ~rel[1:] & ~rel[:-1]
                tv = float(inc.sum())
                fr, fu = (float(inc[both_rel].sum() / tv), float(inc[none_rel].sum() / tv)) if tv > 0 else (float("nan"), float("nan"))
                rec[f"tv_{arm}"], rec[f"tv_on_relaxed_{arm}"], rec[f"tv_on_unrelaxed_{arm}"] = tv, fr, fu
                rec[f"where_{arm}"] = "on relaxed" if fr >= 0.8 else "on unrelaxed" if fu >= 0.8 else "spread"
                g, diff = island[arm]
                isl = []
                for (y, x) in ((int(r["ay"]), int(r["ax"])), (int(r["by"]), int(r["bx"]))):
                    m = (g == g[y, x]) & diff
                    f = float(relaxed[m].mean()) if m.any() else float("nan")
                    isl.append(dict(frac_boundary_relaxed=f, island=bool(m.any() and relaxed[m].all())))
                rec[f"island_{arm}"] = isl
            out.append(rec)

    def summ(rows):
        if not rows:
            return dict(n=0)
        md = lambda k: float(np.nanmedian([r[k] for r in rows]))
        from collections import Counter as Cn
        return dict(n=len(rows), relaxed_share_median=md("relaxed_share"), mean_w_median=md("mean_w"), nI_median=md("nI"),
                    nL_frozen_median=md("nL_frozen"), nL_both_median=md("nL_both"),
                    where_frozen=dict(Cn(r["where_frozen"] for r in rows)), where_both=dict(Cn(r["where_pb_both"] for r in rows)),
                    island_any_frozen=sum(any(e["island"] for e in r["island_frozen"]) for r in rows),
                    island_any_both=sum(any(e["island"] for e in r["island_pb_both"]) for r in rows),
                    tv_on_relaxed_both_median=md("tv_on_relaxed_pb_both"))
    S = {}
    for s in a.stems + ["all 3"]:
        for c in ("s1_internal", "merger_join", "not_a_merge", "all classes"):
            for st in ("fixed under both", "still failing", "all"):
                rows = [r for r in out if (s == "all 3" or r["image"] == s) and (c == "all classes" or r["cls"] == c)
                        and (st == "all" or r["fixed_both"] == (st == "fixed under both"))]
                S[f"{s} | {c} | {st}"] = summ(rows)
    res = dict(header=HEADER, summary=S, pairs=out)
    (OUT / "partc_inspect.json").write_text(json.dumps(res, indent=1, default=float))
    for k, v in S.items():
        if v["n"] and (k.startswith("all 3") or "all classes" in k):
            print(k, json.dumps(v, default=lambda x: round(x, 3) if isinstance(x, float) else x))


def cmd_partc_report(a):
    snap, cls, fail = part_a_class(a.stems)
    arms = ("frozen", "pb_both", "pc_unrelax")
    R = {arm: {r["id"]: r for r in load_rows(arm)["rows"]} for arm in arms}
    U = json.loads((OUT / "unrelax.json").read_text())["images"]

    def er(rows, k, t):
        e = [r for r in rows if r["kind"] == k and r[f"elig_{t}"]]
        return (sum(r[f"fail_{t}"] for r in e) / len(e)) if e else float("nan")

    def flips(X, Y, s):
        out = {}
        for t in ("0.10", "0.30"):
            for k in ("m", "i"):
                ids = [i for i, r in X.items() if r["image"] == s and r["kind"] == k and r[f"elig_{t}"] and r[f"fail_{t}"] != Y[i][f"fail_{t}"]]
                out[f"{k}_{t}"] = dict(n=len(ids), fixed=sum(X[i][f"fail_{t}"] for i in ids), broken=sum(not X[i][f"fail_{t}"] for i in ids))
        fl = lambda Z: {i for i, r in Z.items() if r["image"] == s and r["kind"] == "m" and r["fail_0.30"] and r["bin_0.30"] == "full_leak"}
        out["full_leak_left"], out["full_leak_entered"] = len(fl(X) - fl(Y)), len(fl(Y) - fl(X))
        return out
    per = {}
    for s in a.stems:
        F = [i for i in fail if snap[i]["image"] == s]
        rows = {arm: [r for r in R[arm].values() if r["image"] == s] for arm in arms}
        per[s] = dict(px_changed=U[s]["px_changed"], mask_px=U[s]["mask_px"], n_failing=len(F),
                      fixed_by_class={c: dict(n=sum(cls[i] == c for i in F),
                                              unrelax=sum(cls[i] == c and not R["pc_unrelax"][i]["fail_0.30"] for i in F),
                                              both=sum(cls[i] == c and not R["pb_both"][i]["fail_0.30"] for i in F))
                                      for c in ("s1_internal", "merger_join", "not_a_merge")},
                      split={arm: {t: [(er(rows[arm], "i", t) + er(rows[arm], "m", t)) / 2, er(rows[arm], "m", t), er(rows[arm], "i", t)]
                                   for t in ("0.30", "0.10")} for arm in arms},
                      vs_frozen=flips(R["frozen"], R["pc_unrelax"], s), vs_both=flips(R["pb_both"], R["pc_unrelax"], s))
    nf = sum(not R["pc_unrelax"][i]["fail_0.30"] for i in fail)
    hyp = dict(unrelax_fixes=f"{nf}/{len(fail)}", share=nf / len(fail), relaxation_cuts_the_tie_holds=bool(nf / len(fail) >= 0.5),
               both_fixes=f"{sum(not R['pb_both'][i]['fail_0.30'] for i in fail)}/{len(fail)}",
               start_holds_the_step="not testable: the flat-L start is the existing solve (x = 0, log L = 0)")
    out = dict(header=HEADER, hypotheses=hyp, per_image=per)
    (OUT / "partc_report.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


# ---------------------------------------------------------------- Part D (DIAGNOSTIC UPPER BOUND; no-merge uses no grader input)
def order_stat(vals, labels, q):
    """Per label, the ceil(q·n)-th smallest value (loss.region_order_stat's rule)."""
    o = np.lexsort((vals, labels))
    lv, vv = labels[o], vals[o]
    uq, start, cnt = np.unique(lv, return_index=True, return_counts=True)
    k = np.ceil(q * cnt).astype(int) - 1
    return dict(zip(uq.tolist(), vv[start + np.clip(k, 0, cnt - 1)].tolist()))


def disc(y, x, r, H, W):
    rr, cc = np.mgrid[max(y - int(np.ceil(r)), 0):min(y + int(np.ceil(r)) + 1, H), max(x - int(np.ceil(r)), 0):min(x + int(np.ceil(r)) + 1, W)]
    m = np.hypot(rr - y, cc - x) <= r
    return rr[m], cc[m]


def purity_image(stem, xfile, bdir, rows, status_key="fail_0.30"):
    import phase7m_L as ML
    B = ML.read(bdir, stem)
    with np.load(Path(bdir) / f"{stem}.npz") as z:
        s1 = z["region/s1_units"].astype(np.int64)
    Z = np.load(xfile)
    x, c = Z["x"].astype(np.float64), Z["c"].astype(np.float64)
    n = B["n"].astype(np.float64)
    reg = B["regions"]
    el = ML.eligible(B["masks"])
    lI = CM.log_I(stem).astype(np.float64)
    gI = lI @ G3
    gL = (x[0][..., None] * n + x[1][..., None] * G3) @ G3
    H, W = reg.shape
    uniq = np.unique(reg[el])
    cg = {int(u): float(c[k] @ G3) for k, u in enumerate(uniq)}
    q_el = order_stat(gI[el], s1[el], 0.95)
    valid = np.all(np.isfinite(lI), -1)
    q_all = order_stat(gI[valid], s1[valid], 0.95)
    uq = lambda u: q_el.get(u, q_all.get(u, float("nan")))
    flat_u, flat_r = s1.ravel(), reg.ravel()
    _, first = np.unique(flat_u, return_index=True)
    unit_region = dict(zip(flat_u[first].tolist(), flat_r[first].tolist()))
    region_max = {}
    for u, r_ in unit_region.items():
        v = uq(u)
        if np.isfinite(v):
            region_max[r_] = max(region_max.get(r_, -np.inf), v)
    out = []
    for r in rows:
        if r["image"] != stem or r["kind"] != "m" or not r["elig_0.30"]:
            continue
        ends = []
        for (y, x_, rad) in ((int(r["ay"]), int(r["ax"]), r["ar"]), (int(r["by"]), int(r["bx"]), r["br"])):
            u, g = int(s1[y, x_]), int(reg[y, x_])
            dr, dc = disc(y, x_, rad, H, W)
            gap = cg.get(g, float("nan")) - uq(u)
            ends.append(dict(unit=u, region=g, gap=gap, I=float(np.median(gI[dr, dc])), L=float(gL[dr, dc].mean()),
                             brighter=bool(region_max.get(g, -np.inf) - uq(u) > 0.30)))
        dk, lt = (0, 1) if ends[0]["I"] < ends[1]["I"] else (1, 0)
        pos = lambda v: max(v, 0.0) if np.isfinite(v) else float("nan")
        out.append(dict(id=r["id"], image=stem, fail=bool(r[status_key]), gap_a=ends[0]["gap"], gap_b=ends[1]["gap"],
                        impure=bool(max(ends[0]["gap"], ends[1]["gap"]) > 0.30), brighter=ends[0]["brighter"] or ends[1]["brighter"],
                        pred=pos(ends[dk]["gap"]) - pos(ends[lt]["gap"]), obs=ends[lt]["L"] - ends[dk]["L"]))
    return out


def purity_summary(P):
    import scipy.stats as ST
    def sh(rows, k):
        return (sum(r[k] for r in rows) / len(rows)) if rows else None
    out = {}
    for st in ("fail", "pass"):
        rows = [r for r in P if r["fail"] == (st == "fail")]
        ok = [r for r in rows if np.isfinite(r["pred"]) and np.isfinite(r["obs"])]
        out[st] = dict(n=len(rows), impure_share=sh(rows, "impure"), brighter_share=sh(rows, "brighter"),
                       pearson=float(ST.pearsonr([r["pred"] for r in ok], [r["obs"] for r in ok])[0]) if len(ok) > 2 else None,
                       spearman=float(ST.spearmanr([r["pred"] for r in ok], [r["obs"] for r in ok])[0]) if len(ok) > 2 else None)
    ok = [r for r in P if np.isfinite(r["pred"]) and np.isfinite(r["obs"])]
    out["all_pearson"] = float(ST.pearsonr([r["pred"] for r in ok], [r["obs"] for r in ok])[0]) if len(ok) > 2 else None
    return out


def cmd_purity(a):
    stems = a.stems
    rf, rb = load_rows("frozen")["rows"], load_rows("pb_both")["rows"]
    res = {}
    for arm, rows, xd, bd in (("frozen", rf, x_dir("frozen"), C3B), ("pb_both", rb, x_dir("pb_both"), EOUT / "bundles" / "pb_both")):
        P = [x for s in stems for x in purity_image(s, xd / f"{s}.npz", bd, rows)]
        res[arm] = dict(per_image={s: purity_summary([r for r in P if r["image"] == s]) for s in stems}, pooled=purity_summary(P), pairs=P)
    if a.all60:
        snap = load_rows("snapshot_60")
        cls = {}
        P = []
        for s in snap["stems"]:
            with np.load(C3B / f"{s}.npz") as z:
                s1, gid = z["region/s1_units"], z["group_ids"]
            for r in snap["rows"]:
                if r["image"] == s and r["kind"] == "m":
                    A, Bp = (int(r["ay"]), int(r["ax"])), (int(r["by"]), int(r["bx"]))
                    cls[r["id"]] = "s1_internal" if s1[A] == s1[Bp] else "merger_join" if gid[A] == gid[Bp] else "not_a_merge"
            P += purity_image(s, SNAP / f"{s}.npz", C3B, snap["rows"])
        for p_ in P:
            p_["cls"] = cls[p_["id"]]
        res["snapshot_60"] = dict(pooled=purity_summary(P), by_class={c: purity_summary([r for r in P if r["cls"] == c]) for c in ("s1_internal", "merger_join", "not_a_merge")})
    out = dict(header=HEADER, **{k: {kk: vv for kk, vv in v.items() if kk != "pairs"} for k, v in res.items()})
    (OUT / "partd_purity.json").write_text(json.dumps(dict(out, pairs={k: v.get("pairs") for k, v in res.items()}), indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


def cmd_partd_regions(a):
    snap, cls, fail = part_a_class(a.stems)
    rec = {}
    for s in a.stems:
        with np.load(EOUT / "bundles" / "pb_both" / f"{s}.npz") as z:
            gid, s1b = z["group_ids"].astype(np.int64), z["region/s1_units"].astype(np.int64)
        with np.load(C3B / f"{s}.npz") as z:
            s1 = z["region/s1_units"].astype(np.int64)
        units, same_unit = [], 0
        for i in fail:
            r = snap[i]
            if r["image"] != s:
                continue
            ua, ub = int(s1b[int(r["ay"]), int(r["ax"])]), int(s1b[int(r["by"]), int(r["bx"])])
            same_unit += ua == ub
            for u in (ua, ub):
                if u not in units:
                    units.append(u)
        iso = gid.copy()
        nxt = int(gid.max()) + 1
        for u in units:
            iso[s1b == u] = nxt
            nxt += 1
        for arm, R_ in (("pd_isolate", iso), ("pd_nomerge", s1)):
            (OUT / "regions_partd" / arm).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(OUT / "regions_partd" / arm / f"{s}.npz", regions=R_)
        rec[s] = dict(isolated_units=len(units), pairs_same_unit=int(same_unit), isolated_px=int(np.isin(s1b, units).sum()),
                      regions_both=int(len(np.unique(gid))), regions_isolate=int(len(np.unique(iso))), regions_nomerge=int(len(np.unique(s1))))
    (OUT / "regions_partd.json").write_text(json.dumps(dict(header=HEADER, images=rec), indent=1))
    print(json.dumps(rec, indent=1))


def cmd_partd_report(a):
    snap, cls, fail = part_a_class(a.stems)
    arms = ("frozen", "pd_isolate", "pd_nomerge", "pd_rangesplit", "pd_largeanchor")
    R = {arm: {r["id"]: r for r in load_rows(arm)["rows"]} for arm in arms}
    comp = {r["id"]: r["comp"] for r in json.loads((OUT / "partd_composition.json").read_text())["pairs_3"]}

    def er(rows, k, t):
        e = [r for r in rows if r["kind"] == k and r[f"elig_{t}"]]
        return (sum(r[f"fail_{t}"] for r in e) / len(e)) if e else float("nan")
    per = {}
    for s in a.stems:
        F = [i for i in fail if snap[i]["image"] == s]
        rows = {arm: [r for r in R[arm].values() if r["image"] == s] for arm in arms}
        d = dict(n_failing=len(F), split={arm: {t: [(er(rows[arm], "i", t) + er(rows[arm], "m", t)) / 2, er(rows[arm], "m", t), er(rows[arm], "i", t)]
                                               for t in ("0.30", "0.10")} for arm in arms})
        for arm in arms[1:]:
            d[arm] = dict(fixed_by_class={c: dict(n=sum(cls[i] == c for i in F), fixed=sum(cls[i] == c and not R[arm][i]["fail_0.30"] for i in F))
                                          for c in ("s1_internal", "merger_join", "not_a_merge")})
            fl = {}
            for t in ("0.10", "0.30"):
                for k in ("m", "i"):
                    ids = [i for i, r in R["frozen"].items() if r["image"] == s and r["kind"] == k and r[f"elig_{t}"] and r[f"fail_{t}"] != R[arm][i][f"fail_{t}"]]
                    fl[f"{k}_{t}"] = dict(fixed=sum(R["frozen"][i][f"fail_{t}"] for i in ids), broken=sum(not R["frozen"][i][f"fail_{t}"] for i in ids))
            FL = lambda Z: {i for i, r in Z.items() if r["image"] == s and r["kind"] == "m" and r["fail_0.30"] and r["bin_0.30"] == "full_leak"}
            d[arm].update(flips=fl, full_leak_left=len(FL(R["frozen"]) - FL(R[arm])), full_leak_entered=len(FL(R[arm]) - FL(R["frozen"])))
        per[s] = d
    nf = sum(not R["pd_isolate"][i]["fail_0.30"] for i in fail)
    fx = lambda arm, ids: sum(not R[arm][i]["fail_0.30"] for i in ids)
    rs = [i for i in fail if comp.get(i) == "range_separable"]
    su = [i for i in fail if comp.get(i) == "small_unit_set"]
    pred = dict(isolate_fixes=f"{nf}/{len(fail)}", share=nf / len(fail), prediction_holds=bool(nf / len(fail) >= 0.5),
                nomerge_fixes_report_only=f"{fx('pd_nomerge', fail)}/{len(fail)}",
                rangesplit_fixes_range_separable=f"{fx('pd_rangesplit', rs)}/{len(rs)}",
                rangesplit_prediction_holds=bool(rs and fx("pd_rangesplit", rs) / len(rs) >= 0.7),
                largeanchor_fixes_small_unit_set=f"{fx('pd_largeanchor', su)}/{len(su)}",
                largeanchor_prediction_holds=bool(su and fx("pd_largeanchor", su) / len(su) >= 0.7),
                fixes_by_composition={arm: {k: f"{fx(arm, [i for i in fail if comp.get(i) == k])}/{sum(comp.get(i) == k for i in fail)}"
                                            for k in ("pure", "range_separable", "small_unit_set", "ambiguous")} for arm in arms[1:]},
                all_failing_fixed={arm: f"{fx(arm, fail)}/{len(fail)}" for arm in arms[1:]})
    out = dict(header=HEADER + " pd_nomerge, pd_rangesplit and pd_largeanchor: " + CONFIG_HEADER, prediction=pred, per_image=per)
    (OUT / "partd_report.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(pred, indent=1))


# ---------------------------------------------------------------- Part D amendment 1
CONFIG_HEADER = "CONFIGURATION, NOT ORACLE: these arms take no grader input; grader pairs are used only to evaluate them."
SMALL_PX = 256


def absN(stem):
    j = json.loads((CM.EDGE / "outputs" / "phase8d_rev" / "rho" / f"{stem}.json").read_text())
    rho = j["rho_K1"][0] if isinstance(j["rho_K1"], list) else j["rho_K1"]
    return abs(float(rho)) * float(np.asarray(j["n_med"]) @ G3), float(rho)


def glossy_of():
    sp = json.loads((CM.METRICS / "splits" / "split100.json").read_text())["images"]
    return {r["stem"]: bool(r.get("glossy_pool")) for r in sp}


def composition_image(stem, xfile, rows, cls):
    import phase7m_L as ML
    B = ML.read(C3B, stem)
    with np.load(C3B / f"{stem}.npz") as z:
        s1 = z["region/s1_units"].astype(np.int64)
    c = np.load(xfile)["c"].astype(np.float64)
    reg, el = B["regions"], ML.eligible(B["masks"])
    gI = CM.log_I(stem).astype(np.float64) @ G3
    H, W = reg.shape
    uniq = np.unique(reg[el])
    cg = {int(u): float(c[k] @ G3) for k, u in enumerate(uniq)}
    q_el = order_stat(gI[el], s1[el], 0.95)
    q_all = order_stat(gI.ravel(), s1.ravel(), 0.95)
    uq = lambda u: q_el.get(u, q_all.get(u, float("nan")))
    area = np.bincount(s1.ravel())
    rq = order_stat(gI[el], reg[el], 0.95)
    N, rho = absN(stem)
    out = []
    for r in rows:
        if r["image"] != stem or r["kind"] != "m" or not (r["elig_0.30"] and r["fail_0.30"]):
            continue
        E = []
        for (y, x_, rad) in ((int(r["ay"]), int(r["ax"]), r["ar"]), (int(r["by"]), int(r["bx"]), r["br"])):
            dr, dc = disc(y, x_, rad, H, W)
            E.append((y, x_, float(np.median(gI[dr, dc]))))
        y, x_, _ = min(E, key=lambda e: e[2])
        u, g = int(s1[y, x_]), int(reg[y, x_])
        gap = cg.get(g, float("nan")) - uq(u)
        top = el & (reg == g) & (gI >= rq.get(g, np.inf))
        tu = s1[top]
        small_share = float((area[tu] < SMALL_PX).mean()) if tu.size else float("nan")
        small = bool(small_share > 0.5)
        if not np.isfinite(gap):
            k = "undefined"
        elif gap <= 0.30:
            k = "pure"
        elif gap > N + 0.30:
            k = "range_separable"
        elif small:
            k = "small_unit_set"
        else:
            k = "ambiguous"
        out.append(dict(id=r["id"], image=stem, part_a=cls.get(r["id"]), gap=gap, absN=N, small_share=small_share, small_flag=small, comp=k))
    return out


def comp_summary(P, glossy):
    from collections import Counter as Cn
    n = len(P)
    return dict(n=n, shares={k: v / n for k, v in Cn(r["comp"] for r in P).items()} if n else {}, counts=dict(Cn(r["comp"] for r in P)),
                small_flag_share=(sum(r["small_flag"] for r in P) / n) if n else None,
                glossy_pairs=sum(glossy.get(r["image"], False) for r in P))


def cmd_composition(a):
    glossy = glossy_of()
    snap, cls, fail = part_a_class(a.stems)
    P3 = [x for s in a.stems for x in composition_image(s, x_dir("frozen") / f"{s}.npz", load_rows("frozen")["rows"], cls)]
    S = dict(header=HEADER, absN={s: absN(s) for s in a.stems}, glossy={s: glossy.get(s) for s in a.stems},
             per_image={s: comp_summary([r for r in P3 if r["image"] == s], glossy) for s in a.stems},
             by_part_a={c: comp_summary([r for r in P3 if r["part_a"] == c], glossy) for c in ("s1_internal", "merger_join", "not_a_merge")},
             pooled_3=comp_summary(P3, glossy))
    if a.all60:
        sn = load_rows("snapshot_60")
        cls60 = {}
        for st in sn["stems"]:
            with np.load(C3B / f"{st}.npz") as z:
                s1, gid = z["region/s1_units"], z["group_ids"]
            for r in sn["rows"]:
                if r["image"] == st and r["kind"] == "m":
                    A, Bp = (int(r["ay"]), int(r["ax"])), (int(r["by"]), int(r["bx"]))
                    cls60[r["id"]] = "s1_internal" if s1[A] == s1[Bp] else "merger_join" if gid[A] == gid[Bp] else "not_a_merge"
        P60 = [x for st in sn["stems"] for x in composition_image(st, SNAP / f"{st}.npz", sn["rows"], cls60)]
        S["all_60"] = dict(pooled=comp_summary(P60, glossy),
                           by_part_a={c: comp_summary([r for r in P60 if r["part_a"] == c], glossy) for c in ("s1_internal", "merger_join", "not_a_merge")},
                           glossy_vs_not={str(gv): comp_summary([r for r in P60 if glossy.get(r["image"], False) == gv], glossy) for gv in (True, False)})
    (OUT / "partd_composition.json").write_text(json.dumps(dict(S, pairs_3=P3), indent=1, default=float))
    print(json.dumps(S, indent=1, default=float))


def cmd_partd2_inputs(a):
    import phase7m_L as ML
    rec = {}
    for s in a.stems:
        B = ML.read(C3B, s)
        with np.load(C3B / f"{s}.npz") as z:
            s1 = z["region/s1_units"].astype(np.int64)
        reg, el = B["regions"].astype(np.int64), ML.eligible(B["masks"])
        gI = CM.log_I(s).astype(np.float64) @ G3
        N, rho = absN(s)
        lit = order_stat(gI[el], reg[el], 0.95)
        q_el, q_all = order_stat(gI[el], s1[el], 0.95), order_stat(gI.ravel(), s1.ravel(), 0.95)
        flat_u, flat_r = s1.ravel(), reg.ravel()
        _, first = np.unique(flat_u, return_index=True)
        unit_region = dict(zip(flat_u[first].tolist(), flat_r[first].tolist()))
        out = reg.copy()
        nxt = int(reg.max()) + 1
        split_units = []
        for u, g in sorted(unit_region.items()):
            qu = q_el.get(u, q_all.get(u))
            if g in lit and qu is not None and qu < lit[g] - (N + 0.30):
                out[s1 == u] = nxt
                nxt += 1
                split_units.append(u)
        area = np.bincount(s1.ravel())
        small = area[s1] < SMALL_PX
        for arm, kw in (("pd_rangesplit", dict(regions=out)), ("pd_largeanchor", dict(small_units=small))):
            (OUT / "regions_partd" / arm).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(OUT / "regions_partd" / arm / f"{s}.npz", **kw)
        rec[s] = dict(absN=N, rho=rho, units_split=len(split_units), px_split=int(np.isin(s1, split_units).sum()),
                      small_units=int((area[1:] < SMALL_PX).sum()), small_px=int(small.sum()), eligible_removed=int((small & el).sum()))
    (OUT / "partd2_inputs.json").write_text(json.dumps(dict(header=CONFIG_HEADER, images=rec), indent=1))
    print(json.dumps(rec, indent=1))


# ---------------------------------------------------------------- Part E: energy audit (DIAGNOSTIC)
def terms(P, x, ct):
    """The solver's objective in N·P units, by term."""
    zx, zy = P.K1(x)
    _, Qv = P.f_val(x)
    S_ = float(P.charb(zx, zy))
    M_ = float(P.lam * P.pinball_sum(P.K2(x, ct)))
    Q_ = float(P.N * P.delta * Qv)
    E_ = float(P.N * P.eta * P.E(x))
    return dict(S=S_, M=M_, Q=Q_, E=E_, total=S_ + M_ + Q_ + E_)


def cmd_energy(a):
    import torch
    from scipy import ndimage as ndi
    from training import loss as LS
    from training import pd_param as PP
    from phase7l_runs import DELTA, ETA, Q
    snap, cls, fail = part_a_class(a.stems)
    out = {}
    for arm in ("frozen", "pd_nomerge"):
        recs = []
        for s in a.stems:
            li = loss_inputs(arm, s)
            P = PP.ParamProblem(CM.log_I(s).transpose(2, 0, 1), li["n"].transpose(2, 0, 1), li["w"], li["regions"], li["eligible"],
                                Q, 1.0, DELTA, ETA, kind="an_bg", device="cpu", dtype=torch.float64)
            Z = np.load(x_dir(arm) / f"{s}.npz")
            x = torch.as_tensor(Z["x"], dtype=torch.float64)
            c = torch.as_tensor(Z["c"], dtype=torch.float64)
            ct = c / P.isq[:, None]
            E0 = terms(P, x, ct)
            gap_rel = json.loads((x_dir(arm) / f"{s}.json").read_text())["gap_rel"]
            G = gap_rel * abs(E0["total"])
            n = li["n"].astype(np.float64)
            gI = CM.log_I(s).astype(np.float64) @ G3
            X = Z["x"].astype(np.float64)
            gL = (X[0][..., None] * n + X[1][..., None] * G3) @ G3
            reg = li["regions"]
            H, W = reg.shape
            el_idx = P.idx.numpy()
            lab_full = np.full(H * W, -1, np.int64)
            lab_full[el_idx] = P.lab.numpy()
            for i in fail:
                r = snap[i]
                if r["image"] != s:
                    continue
                E = []
                for (y, x_, rad) in ((int(r["ay"]), int(r["ax"]), r["ar"]), (int(r["by"]), int(r["bx"]), r["br"])):
                    dr, dc = disc(y, x_, rad, H, W)
                    E.append(dict(y=y, x=x_, I=float(np.median(gI[dr, dc])), L=float(gL[dr, dc].mean())))
                dk, lt = sorted(E, key=lambda e: e["I"])
                d = lt["L"] - dk["L"]
                rec = dict(id=i, image=s, part_a=cls[i], d=d, gap_abs=G, gap_rel=gap_rel)
                if d <= 0:
                    rec["cls"] = "no leak step"
                    recs.append(rec)
                    continue
                Rg = reg[dk["y"], dk["x"]]
                M = (reg == Rg) & (gL < lt["L"] - 0.15)
                if not M[dk["y"], dk["x"]]:
                    rec["cls"] = "no basin"
                    recs.append(rec)
                    continue
                lb, _ = ndi.label(M)
                basin = lb == lb[dk["y"], dk["x"]]
                x2 = x.clone()
                x2[1][torch.as_tensor(basin)] += d
                ct2 = ct.clone()
                aff = np.unique(lab_full[np.flatnonzero(basin.ravel())])
                aff = aff[aff >= 0]
                if len(aff):
                    Rpix = P.b - P.Lmap(x2).reshape(P.C, -1)[:, P.idx].T
                    cq = LS.region_order_stat(Rpix, P.lab, P.R, P.q)
                    a_t = torch.as_tensor(aff)
                    ct2[a_t] = cq[a_t] * torch.sqrt(P.Nr[a_t])[:, None]
                E1 = terms(P, x2, ct2)
                dE = {k: E1[k] - E0[k] for k in E0}
                rec.update(basin_px=int(basin.sum()), regions_reset=int(len(aff)), dE=dE,
                           cls="loss prefers leak" if dE["total"] > G else "solver state" if dE["total"] < -G else "near-tie")
                recs.append(rec)
            print(arm, s, "NP", round(E0["total"], 1), "gap", round(G, 2), flush=True)
        from collections import Counter as Cn
        summ = {}
        for s in a.stems + ["all 3"]:
            rows = [r for r in recs if s == "all 3" or r["image"] == s]
            cnt = Cn(r["cls"] for r in rows)
            summ[s] = dict(n=len(rows), shares={k: v / len(rows) for k, v in cnt.items()}, counts=dict(cnt),
                           median_dE={k: {t: float(np.median([r["dE"][t] for r in rows if r["cls"] == k])) for t in ("S", "M", "Q", "E", "total")}
                                      for k in cnt if k in ("loss prefers leak", "solver state", "near-tie")},
                           median_gap=float(np.median([r["gap_abs"] for r in rows])))
        out[arm] = dict(summary=summ, pairs=recs)
    res = dict(header="DIAGNOSTIC: grader pairs choose the pairs audited.", **{k: v["summary"] for k, v in out.items()})
    (OUT / "parte_energy.json").write_text(json.dumps(dict(res, pairs={k: v["pairs"] for k, v in out.items()}), indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


def cmd_arms_report(a):
    """Against frozen, on the Part A failing set: fixes, every flip, full-leak changes, Split, per image (Part E arms)."""
    snap, cls, fail = part_a_class(a.stems)
    arms = ["frozen"] + list(a.arms)
    R = {arm: {r["id"]: r for r in load_rows(arm)["rows"]} for arm in arms}

    def er(rows, k, t):
        e = [r for r in rows if r["kind"] == k and r[f"elig_{t}"]]
        return (sum(r[f"fail_{t}"] for r in e) / len(e)) if e else float("nan")
    per = {}
    for s in a.stems:
        F = [i for i in fail if snap[i]["image"] == s]
        rows = {arm: [r for r in R[arm].values() if r["image"] == s] for arm in arms}
        d = dict(n_failing=len(F), split={arm: {t: [(er(rows[arm], "i", t) + er(rows[arm], "m", t)) / 2, er(rows[arm], "m", t), er(rows[arm], "i", t)]
                                               for t in ("0.30", "0.10")} for arm in arms})
        for arm in arms[1:]:
            fl = {}
            for t in ("0.10", "0.30"):
                for k in ("m", "i"):
                    ids = [i for i, r in R["frozen"].items() if r["image"] == s and r["kind"] == k and r[f"elig_{t}"] and r[f"fail_{t}"] != R[arm][i][f"fail_{t}"]]
                    fl[f"{k}_{t}"] = dict(fixed=sum(R["frozen"][i][f"fail_{t}"] for i in ids), broken=sum(not R["frozen"][i][f"fail_{t}"] for i in ids))
            FL = lambda Z: {i for i, r in Z.items() if r["image"] == s and r["kind"] == "m" and r["fail_0.30"] and r["bin_0.30"] == "full_leak"}
            d[arm] = dict(fixed=sum(not R[arm][i]["fail_0.30"] for i in F),
                          fixed_by_class={c: f"{sum(cls[i] == c and not R[arm][i]['fail_0.30'] for i in F)}/{sum(cls[i] == c for i in F)}"
                                          for c in ("s1_internal", "merger_join", "not_a_merge")},
                          flips=fl, full_leak_left=len(FL(R["frozen"]) - FL(R[arm])), full_leak_entered=len(FL(R[arm]) - FL(R["frozen"])),
                          full_leaks=[len(FL(R["frozen"])), len(FL(R[arm]))])
        per[s] = d
    tot = {arm: f"{sum(not R[arm][i]['fail_0.30'] for i in fail)}/{len(fail)}" for arm in arms[1:]}
    out = dict(header=a.header or CONFIG_HEADER, fixed_total=tot, per_image=per)
    (OUT / f"arms_{a.tag}.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(tot, indent=1))


def cmd_partf_report(a):
    from collections import Counter as Cn
    snap, cls, fail = part_a_class(a.stems)
    comp = {r["id"]: r["comp"] for r in json.loads((OUT / "partd_composition.json").read_text())["pairs_3"]}
    ecls = {r["id"]: r["cls"] for r in json.loads((OUT / "parte_energy.json").read_text())["pairs"]["frozen"]}
    arms = ("pf_tb_frozen", "pf_tb_range")
    R = {arm: {r["id"]: r for r in load_rows(arm)["rows"]} for arm in ("frozen",) + arms}
    rs = [i for i in fail if comp.get(i) == "range_separable"]
    mj = [i for i in fail if cls[i] == "merger_join"]
    fx = lambda arm, ids: [i for i in ids if not R[arm][i]["fail_0.30"]]
    links = {arm: {s: json.loads((x_dir(arm) / f"{s}.json").read_text())["tiebreak"] for s in a.stems} for arm in arms}
    pred = dict(range_tb_fixes_range_separable=f"{len(fx('pf_tb_range', rs))}/{len(rs)}",
                range_tb_prediction_holds=bool(len(fx("pf_tb_range", rs)) / len(rs) >= 0.7),
                frozen_tb_fixes_merger_join=f"{len(fx('pf_tb_frozen', mj))}/{len(mj)}",
                frozen_tb_prediction_holds=bool(len(fx("pf_tb_frozen", mj)) / len(mj) <= 0.10),
                all_failing_fixed={arm: f"{len(fx(arm, fail))}/{len(fail)}" for arm in arms})
    fixed = {arm: [dict(id=i, image=snap[i]["image"], part_a=cls[i], composition=comp.get(i), energy_class_frozen=ecls.get(i))
                   for i in fx(arm, fail)] for arm in arms}
    out = dict(header=CONFIG_HEADER, prediction=pred, links_changed=links,
               fixed_energy_classes={arm: dict(Cn(f["energy_class_frozen"] for f in fixed[arm])) for arm in arms},
               fixed_pairs=fixed)
    (OUT / "partf_report.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "fixed_pairs"}, indent=1, default=float))


def cmd_sam_eval(a):
    """SAM object regions: the arm against configuration 3's snapshot on a split (rows <arm>_<tag> vs snapshot_<tag>):
    Split, ER_m, ER_i at τ* and 0.10, with paired image-bootstrap CIs; the 42 and the 38; val also without 084."""
    import sweep_grade as SG
    A = load_rows(f"{a.arm}_{a.tag}")
    B = load_rows(f"snapshot_{a.tag}")
    P5 = json.loads((CM.EDGE / "outputs" / "sizing" / "records.json").read_text())
    set_of = {x["stem"]: ("the 38" if x["set"] == "draw54" else "the 42") for x in P5}
    rA, rB = {r["id"]: r for r in A["rows"]}, {r["id"]: r for r in B["rows"]}
    ids = [i for i in rB if i in rA]

    def er(rows, k, t):
        e = [r for r in rows if r["kind"] == k and r[f"elig_{t}"]]
        return (sum(r[f"fail_{t}"] for r in e) / len(e)) if e else float("nan")

    def block(sel_img):
        imgs = sorted({rB[i]["image"] for i in ids if sel_img(rB[i]["image"])})
        RA = [rA[i] for i in ids if sel_img(rA[i]["image"])]
        RB = [rB[i] for i in ids if sel_img(rB[i]["image"])]
        out = dict(n_images=len(imgs))
        for t in ("0.30", "0.10"):
            f = lambda rows: [dict(image=r["image"], kind=r["kind"], eligible=r[f"elig_{t}"], fail=r[f"fail_{t}"]) for r in rows]
            sA = (er(RA, "i", t) + er(RA, "m", t)) / 2
            sB = (er(RB, "i", t) + er(RB, "m", t)) / 2
            out[t] = dict(split=[sB, sA], ER_m=[er(RB, "m", t), er(RA, "m", t)], ER_i=[er(RB, "i", t), er(RA, "i", t)],
                          paired_split_diff=SG.paired_split_diff(f(RA), f(RB), imgs, seed=0, B=2000))
        return out
    res = dict(header=CONFIG_HEADER, arm=a.arm, split_name=a.tag, all=block(lambda s: True),
               the_42=block(lambda s: set_of[s] == "the 42"), the_38=block(lambda s: set_of[s] == "the 38"))
    if a.tag == "val":
        res["without_084"] = block(lambda s: s != "taiwei_cui_084")
    al = res["all"]["0.30"]
    gain = al["split"][0] - al["split"][1]
    res["train_rule"] = dict(split_gain_tau_star=gain, er_m_change=al["ER_m"][1] - al["ER_m"][0],
                             passes=bool(gain >= 0.02 and al["ER_m"][1] < al["ER_m"][0])) if a.tag == "60" else None
    (OUT / f"sam_eval_{a.arm}_{a.tag}.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


# ---------------------------------------------------------------- severity breakdown (POST-HOC ANALYSIS)
SEV_HEADER = ("POST-HOC ANALYSIS of existing train solves; adoption still requires a registered rule and val confirmation.")
SEV_ARMS = (("configuration_3", "snapshot_60_sev"), ("sam_hard_veto", "sam_notb_60_sev"), ("soft_22.1", "soft_bstar_60_sev"),
            ("soft_49.5", "soft_b90_60_sev"), ("soft_76.2", "soft_b95_60_sev"))


def cmd_severity(a):
    P5 = json.loads((CM.EDGE / "outputs" / "sizing" / "records.json").read_text())
    set_of = {x["stem"]: ("the 38" if x["set"] == "draw54" else "the 42") for x in P5}
    arms_ = SEV_ARMS if not a.sev_arms else (("configuration_3", "snapshot_60_sev"),) + tuple(tuple(x.split("=")) for x in a.sev_arms)
    R = {nm: {r["id"]: r for r in load_rows(f)["rows"]} for nm, f in arms_}
    base = R["configuration_3"]
    ids = [i for i, r in base.items() if r["kind"] in ("m", "i") and r["elig_0.30"] and r["nI"] > 0 and all(i in R[nm] for nm, _ in arms_)]

    def sev(r, absolute=False):
        v = r["nL"] if r["kind"] == "m" else r["nR"]
        return min(v, 1.0) if absolute else min(v / r["nI"], 1.0)

    def per_image(arm, sel, absolute):
        P = {}
        for i in ids:
            r = R[arm][i]
            if not sel(r["image"]):
                continue
            x = P.setdefault(r["image"], [0.0, 0, 0.0, 0])
            j = 0 if r["kind"] == "m" else 2
            x[j] += sev(r, absolute)
            x[j + 1] += 1
        return P

    def split_of(X):
        S = X.sum(0)
        return (S[0] / S[1] + S[2] / S[3]) / 2

    def compare(arm, sel, absolute):
        A, B = per_image(arm, sel, absolute), per_image("configuration_3", sel, absolute)
        imgs = sorted(B)
        XA = np.array([A[s] for s in imgs], float)
        XB = np.array([B[s] for s in imgs], float)
        idx = np.random.default_rng(0).integers(0, len(imgs), (2000, len(imgs)))
        bs = np.array([split_of(XB[k]) - split_of(XA[k]) for k in idx])
        return dict(base=split_of(XB), arm=split_of(XA), improvement=split_of(XB) - split_of(XA), ci95=np.percentile(bs, [2.5, 97.5]).tolist(),
                    mat_mean=[XB[:, 0].sum() / XB[:, 1].sum(), XA[:, 0].sum() / XA[:, 1].sum()],
                    shadow_mean=[XB[:, 2].sum() / XB[:, 3].sum(), XA[:, 2].sum() / XA[:, 3].sum()], n_images=len(imgs))
    out = dict(header=SEV_HEADER, n_pairs=len(ids), arms={})
    bins = np.linspace(0, 1, 11)
    for nm, _ in arms_:
        rec = dict()
        for key, absl in (("primary", False), ("secondary", True)):
            rec[key] = {st: compare(nm, sel, absl) for st, sel in (("all", lambda s: True), ("the_42", lambda s: set_of[s] == "the 42"),
                                                                   ("the_38", lambda s: set_of[s] == "the 38"))}
        rec["hist_material_leak"] = np.histogram([sev(R[nm][i]) for i in ids if R[nm][i]["kind"] == "m"], bins)[0].tolist()
        rec["hist_shadow_residual"] = np.histogram([sev(R[nm][i]) for i in ids if R[nm][i]["kind"] == "i"], bins)[0].tolist()
        rec["full_leaks"] = sum(1 for r in R[nm].values() if r["kind"] == "m" and r["elig_0.30"] and r["fail_0.30"] and r.get("bin_0.30") == "full_leak")
        fl = []
        for i in ids:
            b, x = base[i], R[nm][i]
            if b["fail_0.30"] != x["fail_0.30"]:
                fl.append(dict(id=i, image=b["image"], kind=b["kind"], change="fixed" if b["fail_0.30"] else "broken",
                               severity_before=sev(b), severity_after=sev(x), bin_before=b.get("bin_0.30"), bin_after=x.get("bin_0.30")))
        rec["flips"] = fl
        summ = {}
        for k in ("m", "i"):
            for ch in ("fixed", "broken"):
                v = [f for f in fl if f["kind"] == k and f["change"] == ch]
                summ[f"{k} {ch}"] = dict(n=len(v), median_before=float(np.median([f["severity_before"] for f in v])) if v else None,
                                         median_after=float(np.median([f["severity_after"] for f in v])) if v else None,
                                         full_leak_before=sum(f["bin_before"] == "full_leak" for f in v))
        rec["flip_summary"] = summ
        p = rec["primary"]
        rec["qualifies"] = bool(p["all"]["improvement"] >= 0.02 and p["all"]["ci95"][0] > 0
                                and np.sign(p["the_42"]["improvement"]) == np.sign(p["the_38"]["improvement"]) == np.sign(p["all"]["improvement"]))
        out["arms"][nm] = rec
    (OUT / f"severity{a.suffix}.json").write_text(json.dumps(out, indent=1, default=float))
    for nm, rec in out["arms"].items():
        p, q = rec["primary"], rec["secondary"]
        print(nm, "| primary all %.4f -> %.4f (impr %+.4f [%.4f, %.4f]) 42 %+.4f 38 %+.4f | secondary impr %+.4f [%.4f, %.4f] | full leaks %d | qualifies %s" % (
            p["all"]["base"], p["all"]["arm"], p["all"]["improvement"], *p["all"]["ci95"], p["the_42"]["improvement"], p["the_38"]["improvement"],
            q["all"]["improvement"], *q["all"]["ci95"], rec["full_leaks"], rec["qualifies"]))
        print("   mat leak mean %.3f -> %.3f, shadow residual mean %.3f -> %.3f" % (*p["all"]["mat_mean"], *p["all"]["shadow_mean"]))
        print("   hist material leak", rec["hist_material_leak"], "| hist shadow residual", rec["hist_shadow_residual"])
        print("   flips", {k: v for k, v in rec["flip_summary"].items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["solve", "grade", "coverage", "compare", "parta", "partb_report", "unrelax_inputs", "partc_inspect", "partc_report", "purity", "partd_regions", "partd_report", "composition", "partd2_inputs", "energy", "arms_report", "partf_report", "sam_eval", "severity"])
    ap.add_argument("--all60", action="store_true")
    ap.add_argument("--rpad", type=int, default=None)
    ap.add_argument("--header", default=None)
    ap.add_argument("--val", action="store_true")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--sev-arms", nargs="*", default=None)
    ap.add_argument("--arm")
    ap.add_argument("--arms", nargs="*")
    ap.add_argument("--stems", nargs="*", default=None)
    ap.add_argument("--ref", default="snapshot")
    ap.add_argument("--tag", default="smoke")
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()
    dict(solve=cmd_solve, grade=cmd_grade, coverage=cmd_coverage, compare=cmd_compare, parta=cmd_parta, partb_report=cmd_partb_report,
         unrelax_inputs=cmd_unrelax_inputs, partc_inspect=cmd_partc_inspect, partc_report=cmd_partc_report,
         purity=cmd_purity, partd_regions=cmd_partd_regions, partd_report=cmd_partd_report,
         composition=cmd_composition, partd2_inputs=cmd_partd2_inputs, energy=cmd_energy, arms_report=cmd_arms_report, partf_report=cmd_partf_report, sam_eval=cmd_sam_eval, severity=cmd_severity)[a.cmd](a)


if __name__ == "__main__":
    main()
