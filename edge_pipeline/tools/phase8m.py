#!/usr/bin/env python3
"""Phase 8m (parallel; CPU only; train + val only): two-stage grouping with the witness rule, strict cannot-links, and
an annotation queue. Definitions: METRICS.md "Phase 8m (parallel)". Outputs under outputs/phase8m/.

    edge_pipeline/run_cpu.sh tools/phase8m.py score [--workers 12]   # Part 0: score v5, out-of-fold contour marks
    edge_pipeline/run_cpu.sh tools/phase8m.py run   [--workers 12]   # Parts 1–2: grouping, evaluation, selection
    edge_pipeline/run_cpu.sh tools/phase8m.py part3 [--workers 8]    # anchor demand (saved solutions, read-only)
    edge_pipeline/run_cpu.sh tools/phase8m.py queue                  # Part 4: annotation queue (generate only)
"""

import argparse
import csv
import hashlib
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase8a_linking import d_kind  # noqa: E402
from phase8b_regions import labels, pool  # noqa: E402
import phase8k as P8K  # noqa: E402
import phase8l as P8L  # noqa: E402
from edge_pipeline import harness as HA  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import file_sha256  # noqa: E402

OUT = SRC.OUT / "phase8m"
MK5 = OUT / "marks_v5"
MK4 = SRC.OUT / "phase8j" / "marks_v4"
GRID = list(product((2.0, 1.0), (0.3, 0.5)))
FL_MAX = 0.05
NEAR_MAX = 1.5
EXCL = "taiwei_cui_084"
CONF_MARGIN, CONF_LEN = 2.0, 64


def cname(tc, dl):
    return f"tc{tc:g}_d{dl:g}"


# ---------------------------------------------------------------- Part 0: score v5 and its marks
def pooled_cv_models(rows, fold, names, fitter):
    from edge_pipeline import shadow_score as SS
    R = P8L.pooled_cv(rows, fold, names, fitter)
    X = SS.raw_matrix([r["f"] for r in rows], names)
    y = np.array([r["y"] for r in rows])
    fo = np.array([fold[r["stem"]] for r in rows])
    R["models"] = [fitter(X[fo != k], y[fo != k]) for k in range(5)]
    return R


def cmd_score(a):
    import phase8j as P8J
    from edge_pipeline import gbt_mono as GM
    from edge_pipeline import shadow_score as SS
    rows, stems, fold = P8L.build_rows()
    P = [dict(r, y=1.0 if r["type"] == "m" else 0.0) for r in rows if r["type"] == "i" or (r["type"] == "m" and r["cls"] == "lightness")]
    V4 = SS.FEATURES + P8J.SEG + ("ext_pidinet_mean",)
    V5 = V4 + ("shadow_pdark", "shadow_pbright")
    fit5 = lambda V, y: GM.fit(V, y, V5, {"shadow_pdark": -1})
    R4 = P8L.pooled_cv(P, fold, V4)
    R5 = pooled_cv_models(P, fold, V5, fit5)
    S = dict(v4=P8L.summarise(R4, P, stems), v5=P8L.summarise(R5, P, stems, R4), thresholds=R5["thresholds"], folds=fold)
    jobs = SRC.jobs_42() + SRC.jobs_38()
    CF = dict(pool(P8J._cfeat_v4, jobs, a.workers))
    MK5.mkdir(parents=True, exist_ok=True)
    shas, cnt = {}, {"42": [0, 0, 0], "38": [0, 0, 0]}
    for s, st in jobs:
        k = fold[st]
        C8 = json.loads((P8L.OUT / "features" / f"{st}.json").read_text())["contours"]
        feats = CF[st]
        ids = np.array(sorted(feats), int)
        for c in ids:
            x = C8.get(str(int(c)), {})
            feats[c]["shadow_pdark"] = x.get("shadow_pdark", np.nan)
            feats[c]["shadow_pbright"] = x.get("shadow_pbright", np.nan)
        lg = SS.score(R5["models"][k], SS.raw_matrix([feats[i] for i in ids], V5)) if len(ids) else np.zeros(0)
        npx = np.array([C8.get(str(int(c)), {}).get("n_px", np.expm1(feats[c].get("length", 0.0))) for c in ids], float)
        t1, t5 = R5["thresholds"][k]["0.01"], R5["thresholds"][k]["0.05"]
        arr = dict(ids=ids, logit=lg, **{"marks_0.01": lg >= t1, "marks_0.05": lg >= t5}, conf=(lg <= t5 - CONF_MARGIN) & (npx >= CONF_LEN))
        np.savez_compressed(MK5 / f"{st}.npz", **arr)
        shas[st] = file_sha256(MK5 / f"{st}.npz")
        ss = "38" if s == SRC.FRESH_SET else "42"
        cnt[ss][0] += int(arr["marks_0.01"].sum())
        cnt[ss][1] += int(arr["conf"].sum())
        cnt[ss][2] += len(ids)
    man = dict(score="v5", features=list(V5), mono={"shadow_pdark": -1}, folds=fold, thresholds=R5["thresholds"], npz_sha256=dict(sorted(shas.items())))
    (MK5 / "manifest.json").write_text(json.dumps(man, indent=1))
    S["manifest_sha256"] = file_sha256(MK5 / "manifest.json")
    S["contours"] = {ss: dict(marked_1pct=v[0] / max(v[2], 1), confident_shadow=v[1] / max(v[2], 1), n=v[2]) for ss, v in cnt.items()}
    txt = json.dumps(S, indent=1, default=float)
    (OUT / "score.json").write_text(txt)
    L = ["# Phase 8m Part 0: score v5 (v4 + constrained sidedness) and its out-of-fold marks", "", f"score.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`.",
         f"Marks manifest SHA-256 `{S['manifest_sha256']}`.", "", "| score | AUC [CI] | recall 1% / 5% | FPR 1% / 5% | recall 1% 42 / 38 | hard recall 1% / 5% |", "|---|---|---|---|---|---|"]
    for nm in ("v4", "v5"):
        e = S[nm]
        L.append(f"| {nm} | {e['auc']['value']:.3f} [{e['auc']['ci95'][0]:.3f}, {e['auc']['ci95'][1]:.3f}] | {e['recall_0.01']:.3f} / {e['recall_0.05']:.3f} | "
                 f"{e['fpr_0.01']:.3f} / {e['fpr_0.05']:.3f} | {e['recall_0.01_42']:.3f} / {e['recall_0.01_38']:.3f} | {e['hard_recall_0.01']:.3f} / {e['hard_recall_0.05']:.3f} |")
    L += ["", f"Contours (share marked at 1% / confident shadow): {S['contours']}"]
    (OUT / "score.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def load_marks(d, stem, sha):
    M = json.loads((d / "manifest.json").read_text())
    if file_sha256(d / "manifest.json") != sha:
        raise SystemExit(f"{d}: manifest changed")
    p = d / f"{stem}.npz"
    if file_sha256(p) != M["npz_sha256"][stem]:
        raise SystemExit(f"{stem}: marks file differs from the manifest")
    with np.load(p) as z:
        return {k: z[k] for k in z.files}, M


# ---------------------------------------------------------------- Parts 1–2
def _run_one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import adapters as AD
    from edge_pipeline import bundle_reader as BR
    from edge_pipeline import config as CF
    from edge_pipeline import cues as CU
    from edge_pipeline import labels as LB
    from edge_pipeline import linking as LK
    from edge_pipeline import linking_v2 as L2
    from edge_pipeline import linking_v3 as L3
    from edge_pipeline import pipeline as PL
    from edge_pipeline import region_eval as RV
    from edge_pipeline import regions as RE
    from edge_pipeline import regions_v4 as R4
    from edge_pipeline import split_trace as ST
    from edge_pipeline.provenance import LOCK
    setname, stem, ibm, sha5, sha4 = job
    prm = CF.load(SRC.ROOT / "configs" / "working_default_regions_v1.yaml").policy.regions.builder
    ev, g0, prov = AD.load(setname, stem)
    units, _ = RE.load_s1(stem, prm, prov["inputs"])
    b = BR.read_bundle(P8K.V1, stem, expect_env_hash=file_sha256(LOCK))
    if not np.array_equal(b["region"]["s1_units"], units):
        raise SystemExit(f"{stem}: bundle s1_units differ")
    s2 = b["region"]["s2"].astype(np.int32)
    rag = b["region"]["rag"]
    reg_of = ST.region_of_units(units, s2)
    im, _, _, _ = PL.region_inputs(setname, stem, ev, g0, prm)
    core = RE.unit_core(units, im, prm)
    K = int(units.max())
    N = LK.nodes(units, im, prm, {k: RE.stats_of(im, core[k]) for k in range(1, K + 1)}, core)
    z = np.load(P8K.OUT / "state" / f"{stem}.npz")
    if not np.array_equal(z["units"], units):
        raise SystemExit(f"{stem}: Phase 8k units differ")
    st, part, anch = z["unit_state"], z["participating"], z["anchoring"]
    ids = np.flatnonzero(part)
    pos = -np.ones(K + 1, np.int64)
    pos[ids] = np.arange(len(ids))
    W = units.shape[1]
    rr = R4.load_rho(stem)
    rho, anchor = float(rr["rho"]), float(rr["anchor"])
    lab, _ = CU.contours(ev.get("step.raw"))
    ks = rag[:, 4].astype(bool)
    m5, _ = load_marks(MK5, stem, sha5)
    m4, M4 = load_marks(MK4, stem, sha4)
    marked5 = set(int(i) for i in m5["ids"][m5["marks_0.01"].astype(bool)])
    conf5 = set(int(i) for i in m5["ids"][m5["conf"].astype(bool)])
    marked4 = set(int(i) for i in m4["ids"][m4["marks_0.01"].astype(bool)])
    npx = np.bincount(lab.ravel())
    t5 = M4["thresholds"][M4["folds"][stem]]["0.05"]
    conf4 = {int(c) for c, l in zip(m4["ids"].tolist(), m4["logit"].tolist()) if l <= t5 - CONF_MARGIN and c < len(npx) and npx[c] >= CONF_LEN}

    def cannot_idx(marked):
        cut = L2.marked_edges(units, rag, lab, marked, RE.gamma_triples)
        cu = np.c_[rag[:, 0], rag[:, 1]].astype(np.int64)[ks | cut]
        cu = cu[(pos[cu[:, 0]] >= 0) & (pos[cu[:, 1]] >= 0)]
        return np.c_[pos[cu[:, 0]], pos[cu[:, 1]]], int(cut.sum())
    c5, n_cut5 = cannot_idx(marked5)
    c4, _ = cannot_idx(marked4)
    wedge5 = L2.marked_edges(units, rag, lab, conf5, RE.gamma_triples)
    wedge4 = L2.marked_edges(units, rag, lab, conf4, RE.gamma_triples)
    lv, isd, cov, nz, tg = N.level[ids], N.isd[ids], N.cov[ids], N.noise[ids], N.tg[ids]
    stp, anp = st[ids], anch[ids]

    def witnesses(d, kind, wedge):
        out = []
        for (u, v), w in zip(rag[:, :2].astype(int), wedge):
            if not w or pos[u] < 0 or pos[v] < 0 or not (anch[u] and anch[v]) or {int(st[u]), int(st[v])} != {1, 2}:
                continue
            i, j = pos[u], pos[v]
            if kind[i, j] == 2 and d[i, j] <= 1:
                out.append((i, j) if st[u] == 1 else (j, i))
        return out
    cset5 = {(int(a_), int(b_)) for a_, b_ in c5} | {(int(b_), int(a_)) for a_, b_ in c5}
    groups, summ, cands = {}, dict(n_cut5=n_cut5, cfg={}), {}
    rng = np.random.default_rng(int(hashlib.sha256(stem.encode()).hexdigest()[:8], 16))
    for tc, dl in GRID:
        nm = cname(tc, dl)
        d, kind, _, _, _ = L2.distance_matrix(lv, isd, cov, nz, tg, stp, anp, prm, prm.floor, tc, dl, rho, anchor, c5)
        lab1 = L2.complete_groups(L3.stage1_distance(d, kind, stp), anp)
        C, members, anchors, of = L3.cluster_nodes(lab1, anp, lv, isd, cov, nz, tg, stp)
        k = len(members)
        Wt = witnesses(d, kind, wedge5)
        wp = sorted({x for w in Wt for x in w})
        wi = {x: k + i for i, x in enumerate(wp)}
        nd = lambda key, arr: np.concatenate([C[key], arr[wp]]) if wp else C[key]
        dc, kc, _, nc, _ = L2.distance_matrix(nd("level", lv), nd("isd", isd), nd("cov", cov), nd("noise", nz), nd("tg", tg), nd("state", stp),
                                              np.ones(k + len(wp), bool), prm, prm.floor, tc, dl, rho, anchor, np.zeros((0, 2), np.int64))
        ML = np.zeros((len(Wt), k), bool)
        MS = np.zeros((len(Wt), k), bool)
        for w, (a_, b_) in enumerate(Wt):
            ML[w] = ((kc[wi[a_], :k] == 1) & (dc[wi[a_], :k] <= 1)) | (np.arange(k) == of[a_])
            MS[w] = ((kc[wi[b_], :k] == 1) & (dc[wi[b_], :k] <= 1)) | (np.arange(k) == of[b_])
        witnessed = (MS.T.astype(int) @ ML.astype(int)) > 0 if len(Wt) else np.zeros((k, k), bool)     # [S, L]
        lit = np.flatnonzero(C["state"] == 1)
        sh = np.flatnonzero(C["state"] == 2)
        cand, near, nval = [], [], 0
        for S in sh:
            for Lc in lit[(kc[S, lit] == 2)]:
                dd = dc[S, Lc]
                if dd <= 1 and witnessed[S, Lc]:
                    idx = np.concatenate([core[int(ids[p])] for p in anchors[S]])
                    lift = C["level"][Lc] @ nc[S, Lc] - C["level"][S] @ nc[S, Lc]
                    if L2.block_brightness(idx, im.p, nc[S, Lc], W) + lift > anchor:
                        nval += 1
                        continue
                    cand.append((float(dd), int(S), int(Lc)))
                elif 1 < dd <= NEAR_MAX:
                    near.append((float(dd), int(S), int(Lc), bool(witnessed[S, Lc])))
        grp, joins = L3.join(cand, members, cset5, k)
        ug = np.zeros(K + 1, np.int64)
        nxt = k + 1
        for i in range(len(ids)):
            if of[i] >= 0:
                ug[ids[i]] = grp[of[i]] + 1
        for u in range(1, K + 1):
            if ug[u] == 0:
                ug[u] = nxt
                nxt += 1
        groups[nm] = ug
        d2 = OUT / "groups" / nm
        d2.mkdir(parents=True, exist_ok=True)
        cl = np.zeros(K + 1, np.int64)
        cl[ids] = of + 1
        np.savez_compressed(d2 / f"{stem}.npz", unit_group=ug.astype(np.int32), cluster=cl.astype(np.int32))
        summ["cfg"][nm] = dict(n_clusters=k, n_lit=len(lit), n_shadow=len(sh), n_witness=len(Wt), n_cand=len(cand), n_joins=len(joins),
                               n_validator_cut=nval, n_near=len(near), multi_clusters=int(sum(len(m) > 1 for m in members)),
                               pre=P8K.group_summary(ug, units, reg_of, st, anch, np.bincount(units.ravel(), weights=im.valid.ravel().astype(float), minlength=K + 1)))

        def piece_pair(S, Lc):
            pl = [int(ids[p]) for p in anchors[Lc]]
            ps = [int(ids[p]) for p in anchors[S]]
            ok = [(u, v) for u in pl for v in ps if reg_of[u] != reg_of[v]]
            if not ok:
                return None
            u, v = ok[int(rng.integers(len(ok)))]
            n_ = C["isd"][S] + C["isd"][Lc]
            n_ /= np.linalg.norm(n_)
            s = float((C["level"][S] - C["level"][Lc]) @ n_)
            return dict(lit=u, shadow=v, s=s, s_minus_rho=s - rho)
        cands[nm] = dict(linked=[dict(d=dd, **pp) for S, Lc, dd in joins if (pp := piece_pair(S, Lc))],
                         near=[dict(d=dd, witnessed=w_, **pp) for dd, S, Lc, w_ in near if (pp := piece_pair(S, Lc))])
    # witness-only variant: Phase 8k's pick with unwitnessed lit–shadow unit links cut
    d, kind, _, nbar, _ = L2.distance_matrix(lv, isd, cov, nz, tg, stp, anp, prm, prm.floor, 2.0, 0.5, rho, anchor, c4)
    Wt = witnesses(d, kind, wedge4)
    n = len(ids)
    same = (kind == 1) & (d <= 1)
    np.fill_diagonal(same, True)
    wit = np.zeros((n, n), bool)
    if Wt:
        A = np.stack([same[:, a_] for a_, _ in Wt], 1)
        B = np.stack([same[:, b_] for _, b_ in Wt], 1)
        wl = (A.astype(int) @ B.T.astype(int)) > 0                    # [lit piece, shadowed piece]
        wit = wl | wl.T
    dw = np.where((kind == 2) & ~wit, np.inf, d)

    def bright(v, nvec):
        return L2.block_brightness(core[int(ids[v])], im.p, nvec, W)
    _, gpost, rounds = L2.validate(dw, kind, stp, lv, nbar, bright, anchor, anp)
    ug = np.zeros(K + 1, np.int64)
    ug[ids] = gpost + 1
    nxt = int(ug.max()) + 1
    for u in range(1, K + 1):
        if ug[u] == 0:
            ug[u] = nxt
            nxt += 1
    groups["witness_only"] = ug
    (OUT / "groups" / "witness_only").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "groups" / "witness_only" / f"{stem}.npz", unit_group=ug.astype(np.int32))
    groups["ref8k"] = np.load(P8K.OUT / "groups" / "tc2_d0.5" / f"{stem}.npz")["unit_group"].astype(np.int64)
    # pairs
    ann, _ = LB.v11_file(stem)
    P = [dict(p) for p in ibm]
    for p in ann["pairs"]:
        if p["type"] == "d" and d_kind(p):
            q = LB.q_from_v11(p, stem)
            P.append(dict(t=q["t"], type=d_kind(p), q=q, w4=1.0, illum=p.get("illumination")))
    ang = LB.angle_classes(setname, stem, P)
    H = units.shape[0]
    lum = im.p.reshape(H, W, 3).mean(-1)
    recs = []
    for p in P:
        q = p["q"]
        ar, ac, br, bc = (int(round(float(q[k_]))) for k_ in ("a_row", "a_col", "b_row", "b_col"))
        ha, hb = int(q["half_a"]), int(q["half_b"])
        ua, ub = RV.end_label(units, ar, ac, ha), RV.end_label(units, br, bc, hb)
        r = dict(t=p["t"], type=p["type"], w4=float(p["w4"]), cls=ang[p["t"]][1], illum=p.get("illum"),
                 ra=RV.end_label(s2, ar, ac, ha), rb=RV.end_label(s2, br, bc, hb), ua=ua, ub=ub, g={})
        la, lb_ = P8K.patch_mean(lum, ar, ac, ha, im.valid), P8K.patch_mean(lum, br, bc, hb, im.valid)
        if np.isfinite(la) and np.isfinite(lb_) and ua > 0 and ub > 0:
            sa, sb = int(st[ua]), int(st[ub])
            r["dark_state"], r["bright_state"] = (sa, sb) if la <= lb_ else (sb, sa)
        for key, ug_ in groups.items():
            r["g"][key] = bool(ua > 0 and ub > 0 and ug_[ua] == ug_[ub])
        recs.append(r)
    return dict(set=setname, stem=stem, split=SRC.split_of(stem), recs=recs, summ=summ, cands=cands,
                wo=dict(n_witness=len(Wt), rounds=rounds))


def cmd_run(a):
    T = labels()
    sha5, sha4 = file_sha256(MK5 / "manifest.json"), file_sha256(MK4 / "manifest.json")
    res = pool(_run_one, [(s, st, T[(s, st)], sha5, sha4) for s, st in SRC.jobs_42() + SRC.jobs_38()], a.workers)
    sub = P8K.subsets(res)
    sub["val_no084"] = [r for r in sub["val"] if r["stem"] != EXCL]
    names = [cname(*g) for g in GRID]
    keys = names + ["witness_only", "ref8k"]
    tabs = {sp: {k: P8K.metrics(R, k) for k in keys} for sp, R in sub.items()}
    tr = tabs["train"]
    adm = [nm for nm in names if tr[nm]["pooled_fl"]["value"] <= FL_MAX]
    order = {cname(*g): g for g in GRID}
    adm.sort(key=lambda nm: (-tr[nm]["dR_cov"]["value"], -tr[nm]["i_cov_w"]["value"], order[nm][0], order[nm][1]))
    pick = adm[0] if adm else None
    conf = {}
    for sp in ("val", "val_no084"):
        conf[sp] = {nm: dict(pooled=tabs[sp][nm]["pooled_fl"]["value"], dR_ci_lo=tabs[sp][nm]["dR_cov"]["ci95"][0],
                             confirmed=bool(tabs[sp][nm]["pooled_fl"]["value"] <= FL_MAX and tabs[sp][nm]["dR_cov"]["ci95"][0] > 0)) for nm in names}
    stage = {sp: {nm: {f: int(sum(X["summ"]["cfg"][nm][f] for X in R)) for f in ("n_clusters", "n_lit", "n_shadow", "n_witness", "n_cand", "n_joins",
                                                                              "n_validator_cut", "n_near", "multi_clusters")} for nm in names} for sp, R in sub.items()}
    S = dict(n_images={sp: len(R) for sp, R in sub.items()}, keys=keys, admissible=adm, pick=pick, confirmation=conf, tables=tabs, stage=stage,
             cut5=int(sum(X["summ"]["n_cut5"] for X in res)), witness_only=dict(n_witness=int(sum(X["wo"]["n_witness"] for X in res)),
                                                                                 validation_removed=int(sum(sum(X["wo"]["rounds"]) for X in res))))
    (OUT / "records.json").write_text(json.dumps([{k: X[k] for k in ("set", "stem", "split", "recs", "cands")} for X in res], default=float))
    txt = json.dumps(S, indent=1, default=float)
    (OUT / "part1_2.json").write_text(txt)
    (OUT / "part1_2.md").write_text(render(S, hashlib.sha256(txt.encode()).hexdigest()))
    print(json.dumps(dict(pick=pick, admissible=adm, confirmation=conf), indent=1, default=float))


def f3(d):
    return f"{d['value']:.3f} [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]"


def render(S, sha):
    L = ["# Phase 8m Parts 1–2: two-stage grouping with the witness rule", "", f"part1_2.json SHA-256 `{sha}`.", "",
         f"RAG edges cut by v5 marks at 1%: {S['cut5']}. Witness-only variant: {S['witness_only']}.", "",
         f"**Pick (train): {S['pick']}**; admissible (pooled ≤ {FL_MAX}): {', '.join(S['admissible']) or 'none'}.", ""]
    for sp, C in S["confirmation"].items():
        L += [f"- {sp}: " + "; ".join(f"{nm} pooled {c['pooled']:.3f}, d_R CI low {c['dR_ci_lo']:.3f}, confirmed {c['confirmed']}" for nm, c in C.items())]
    L += ["", "Stage counts (all 80): " + "; ".join(f"{nm}: {v}" for nm, v in S["stage"]["all"].items()), ""]
    for sp in ("train", "val", "val_no084", "42", "38"):
        L += [f"## {sp} ({S['n_images'][sp]} images); pairs with ends in different S2 regions", "",
              "| groups | pooled FL m ∪ d_L | m FL (w) | m FL lightness / chromatic (w) | m FL (count) | d_L FL (count) | d_R coverage | d_R same / different light | "
              "shadow pairs (w) | lit+shadowed pieces grouped (w), different pieces | same, different regions | b FL (w) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k in S["keys"]:
            M = S["tables"][sp][k]
            L.append(f"| {k}{' **(pick)**' if k == S['pick'] else ''} | {f3(M['pooled_fl'])} | {f3(M['m_fl_w'])} | {M['m_fl_w_lightness']['value']:.3f} / {M['m_fl_w_chromatic']['value']:.3f} | "
                     f"{M['m_fl_count']} | {M['dL_fl']['value']:.3f} ({M['dL_fl_count']}) | {f3(M['dR_cov'])} | {M['dR_cov_illum_same']['value']:.3f} / "
                     f"{M['dR_cov_illum_different']['value']:.3f} (n {M['dR_cov_illum_different']['n']}) | {f3(M['i_cov_w'])} | {f3(M['i_cov_w_litshadow'])} (n {M['i_cov_w_litshadow']['n']}) | "
                     f"{f3(M['i_cov_w_litshadow_regpop'])} (n {M['i_cov_w_litshadow_regpop']['n']}) | {M['b_fl_w']['value']:.3f} |")
        L.append("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- Part 3
def _p3_one(job):
    from edge_pipeline import bundle_reader as BR
    from edge_pipeline import linking_v2 as L2
    from edge_pipeline.provenance import LOCK
    setname, stem, gnames = job
    sys.path.insert(0, str(SRC.ROOT.parent / "metrics"))
    from core import config as KC
    from core import io as IO
    lI = IO.load_image(KC.load_config(), stem)["lI"].astype(np.float64)
    z = np.load(P8K.OUT / "state" / f"{stem}.npz")
    units, st, anch = z["units"].astype(np.int64), z["unit_state"], z["anchoring"]
    K = int(units.max())
    s2v1 = BR.read_bundle(P8K.V1, stem, expect_env_hash=file_sha256(LOCK))["region"]["s2"]
    G3 = np.ones(3) / np.sqrt(3)
    rows = {}
    for sol, (run, bdir) in P8K.SOLUTIONS.items():
        b = BR.read_bundle(bdir, stem, expect_env_hash=file_sha256(LOCK))
        r = b["region"]
        if not np.array_equal(r["s2"], s2v1):
            raise SystemExit(f"{stem}: {sol} s2 differs from regions v1")
        el = ~(r["mask/band"].astype(bool) | r["mask/sky"].astype(bool) | r["mask/saturated"].astype(bool) | r["mask/small"].astype(bool))
        x = np.load(P8K.RUNS / run / f"{stem}.npz")["x"].astype(np.float64)
        lR = lI - (x[0][..., None] * b["isd"].astype(np.float64) + x[1][..., None] * G3)
        lab = units[el]
        vals = lR[el]
        order = np.argsort(lab, kind="stable")
        bounds = np.searchsorted(lab[order], np.arange(K + 2))
        cnt = np.diff(bounds)[:K + 1]
        med = np.full((K + 1, 3), np.nan)
        for u in range(1, K + 1):
            if cnt[u]:
                med[u] = np.median(vals[order[bounds[u]:bounds[u + 1]]], 0)
        rows[sol] = {}
        for gname in gnames:
            gd = OUT / "groups" / gname if gname != "ref8k" else P8K.OUT / "groups" / "tc2_d0.5"
            ug = np.load(gd / f"{stem}.npz")["unit_group"].astype(np.int64)
            o = np.full(K + 1, np.nan)
            kind = np.zeros(K + 1, np.int8)
            for g in np.unique(ug[1:]):
                mem = np.flatnonzero(ug == g)
                mem = mem[(mem > 0)]
                mem = mem[cnt[mem] > 0]
                an = mem[anch[mem]]
                if len(mem) < 2 or not len(an):
                    continue
                c = L2.weiszfeld(med[an], cnt[an].astype(float))
                o[mem] = np.sqrt(((med[mem] - c) ** 2).mean(1))
                sts = set(st[mem].tolist())
                kind[mem] = 2 if (1 in sts and 2 in sts) else 1
            ks_ = np.flatnonzero(np.isfinite(o))
            rows[sol][gname] = dict(o=o[ks_].tolist(), w=cnt[ks_].tolist(), state=st[ks_].tolist(), kind=kind[ks_].tolist())
    return dict(set=setname, stem=stem, split=SRC.split_of(stem), rows=rows)


def cmd_part3(a):
    S1 = json.loads((OUT / "part1_2.json").read_text())
    gnames = [g for g in (S1["pick"], "witness_only", "ref8k") if g]
    res = pool(_p3_one, [(s, st, gnames) for s, st in SRC.jobs_42() + SRC.jobs_38()], a.workers)
    sub = P8K.subsets(res)
    sub["val_no084"] = [r for r in sub["val"] if r["stem"] != EXCL]
    S = dict(pick=S1["pick"], d2_recorded=P8K.D2_RECORDED, solutions={})
    for sol in P8K.SOLUTIONS:
        S["solutions"][sol] = {}
        for g in gnames:
            T = {}
            for sp, R in sub.items():
                o, w, s_, k_ = (np.asarray(sum((X["rows"][sol][g][f] for X in R), [])) for f in ("o", "w", "state", "kind"))
                T[sp] = dict(all=P8K.dist(o, w), group_litshadow=P8K.dist(o[k_ == 2], w[k_ == 2]), group_samelight=P8K.dist(o[k_ == 1], w[k_ == 1]),
                             **{f"state_{P8K.STATE_NAME[k]}": P8K.dist(o[s_ == k], w[s_ == k]) for k in P8K.STATE_NAME})
            S["solutions"][sol][g] = T
    txt = json.dumps(S, indent=1, default=float)
    (OUT / "part3.json").write_text(txt)
    L = ["# Phase 8m Part 3: anchor demand (pieces at their median level)", "", f"part3.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`.",
         f"D2 recorded: median {P8K.D2_RECORDED['median']}, p90 {P8K.D2_RECORDED['p90']}.", ""]
    for sol, Y in S["solutions"].items():
        L += [f"## {sol}", "", "| groups | set | pieces | median | q25–q75 | p90 | px-weighted median / p90 | lit–shadow groups | same-light groups |", "|---|---|---|---|---|---|---|---|---|"]
        for g, T in Y.items():
            for sp in ("42", "38", "train", "val", "val_no084", "all"):
                D = T[sp]
                if not D["all"]["n"]:
                    continue
                md = lambda k: f"{D[k]['median']:.3f} (n {D[k]['n']})" if D[k]["n"] else "–"
                L.append(f"| {g} | {sp} | {D['all']['n']} | {D['all']['median']:.3f} | {D['all']['q25']:.3f}–{D['all']['q75']:.3f} | {D['all']['p90']:.3f} | "
                         f"{D['all']['w_median']:.3f} / {D['all']['w_p90']:.3f} | {md('group_litshadow')} | {md('group_samelight')} |")
        L.append("")
    (OUT / "part3.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------- Part 4: annotation queue
def crop(tone, mask, pad=32, mn=128, h=256):
    import cv2
    rr, cc = np.nonzero(mask)
    H, W = mask.shape
    r0, r1, c0, c1 = rr.min(), rr.max() + 1, cc.min(), cc.max() + 1
    cr, cc_ = (r0 + r1) / 2, (c0 + c1) / 2
    hh, ww = max(r1 - r0 + 2 * pad, mn), max(c1 - c0 + 2 * pad, mn)
    a0, a1 = int(max(0, cr - hh / 2)), int(min(H, cr + hh / 2))
    b0, b1 = int(max(0, cc_ - ww / 2)), int(min(W, cc_ + ww / 2))
    im = tone[a0:a1, b0:b1].copy()
    m = mask[a0:a1, b0:b1].astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(im, cs, -1, (255, 0, 255), 2)
    s = h / im.shape[0]
    return cv2.resize(im, (max(1, int(round(im.shape[1] * s))), h), interpolation=cv2.INTER_AREA)


def cmd_queue(a):
    import cv2
    SRC.ie_path()
    import common as C
    from edge_pipeline import adapters as AD
    S1 = json.loads((OUT / "part1_2.json").read_text())
    pick = S1["pick"]
    if not pick:
        raise SystemExit("no pick")
    R = [X for X in json.loads((OUT / "records.json").read_text()) if X["split"] == "train"]
    pools = {k: [(X["set"], X["stem"], c) for X in R for c in X["cands"][pick][k]] for k in ("linked", "near")}
    rng = np.random.default_rng(0)
    items = []
    for k in ("linked", "near"):
        n = min(75, len(pools[k]))
        for i in rng.choice(len(pools[k]), n, replace=False):
            items.append((k,) + pools[k][int(i)])
    order = np.random.default_rng(1).permutation(len(items))
    q = OUT / "queue"
    q.mkdir(parents=True, exist_ok=True)
    rows, keys, cache = [], [], {}
    for n_, j in enumerate(order):
        kind, setname, stem, c = items[int(j)]
        if stem not in cache:
            img = C.load_rgb(AD.image_inputs(setname, stem)["image"])
            cache = {stem: (C.tone(img), np.load(P8K.OUT / "state" / f"{stem}.npz")["units"])}
        tone, units = cache[stem]
        tone = np.ascontiguousarray(tone[..., ::-1])
        A = crop(tone, units == c["lit"])
        B = crop(tone, units == c["shadow"])
        gap = np.full((256, 8, 3), 255, np.uint8)
        item = f"q{n_ + 1:03d}"
        cv2.imwrite(str(q / f"{item}.png"), np.concatenate([A, gap, B], 1))
        rows.append(dict(item=item, stem=stem, crop=f"{item}.png", lit_piece=c["lit"], shadowed_piece=c["shadow"], label=""))
        keys.append(dict(item=item, decision=kind, config=pick, d=c["d"], s=c["s"], s_minus_rho=c["s_minus_rho"], witnessed=c.get("witnessed", True)))
    for fn, rr in (("queue.csv", rows), ("key.csv", keys)):
        with open(q / fn, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0]))
            w.writeheader()
            w.writerows(rr)
    info = dict(pick=pick, available={k: len(v) for k, v in pools.items()}, drawn={k: sum(1 for i in items if i[0] == k) for k in pools},
                images=len({i[2] for i in items}), queue_sha256=file_sha256(q / "queue.csv"), key_sha256=file_sha256(q / "key.csv"))
    (q / "info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("score", "run", "part3", "queue"))
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    dict(score=cmd_score, run=cmd_run, part3=cmd_part3, queue=cmd_queue)[a.cmd](a)


if __name__ == "__main__":
    main()
