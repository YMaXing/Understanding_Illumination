#!/usr/bin/env python3
"""Phase 8k (parallel; CPU only; train + val only): linking v2. Definitions: METRICS.md "Phase 8k (parallel)" and
"Amendment to Phase 8k". Outputs under outputs/phase8k/.

    edge_pipeline/run_cpu.sh tools/phase8k.py run   [--workers 12]   # Parts 1–4: states, links, unit groups, selection
    edge_pipeline/run_cpu.sh tools/phase8k.py part5 [--workers 12]   # the anchor's demand (saved solutions, read-only)
"""

import argparse
import hashlib
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase8a_linking import d_kind, rate  # noqa: E402
from phase8b_regions import labels, pool  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import file_sha256  # noqa: E402

OUT = SRC.OUT / "phase8k"
V1 = SRC.OUT / "bundles" / "working_default_regions_v1"
SYN = SRC.OUT / "phase8j" / "ext" / "synshadow"
MARKS = SRC.OUT / "phase8j" / "marks_v4"
REF8B = SRC.OUT / "phase8b" / "linking" / "dp0.2_tc2_average_k1"
GRID = list(product((2.0, 1.0), (0.3, 0.5)))                 # τ_c × δ
FL_MAX, DL_MAX = 0.05, 2
MAIN = SRC.ROOT.parents[1] / "codebase"                       # the GPU session's checkout (read-only)
RUNS = MAIN / "training" / "outputs" / "phase7l" / "runs"
SOLUTIONS = {"flattening_reference": ("C_an_bg__illum_only__lam1", SRC.OUT / "bundles" / "illum_only_regions_v1"),
             "D1": ("D1", MAIN / "edge_pipeline" / "outputs" / "phase7g" / "bundles" / "illum_only_regions_v1_scorerelax_fpr0.1_adaptive")}
D2_RECORDED = dict(median=0.39, p90=1.03, n=6557)
STATE_NAME = {1: "lit", 2: "shadowed", 3: "uncertain"}


def cname(tc, dl):
    return f"tc{tc:g}_d{dl:g}"


def marks_manifest_sha():
    return file_sha256(MARKS / "manifest.json")


def load_marked(stem, man_sha):
    M = json.loads((MARKS / "manifest.json").read_text())
    if file_sha256(MARKS / "manifest.json") != man_sha:
        raise SystemExit("marks manifest changed during the run")
    p = MARKS / f"{stem}.npz"
    if file_sha256(p) != M["npz_sha256"][stem]:
        raise SystemExit(f"{stem}: marks file differs from the manifest")
    with np.load(p) as z:
        return set(int(i) for i in z["ids"][z["marks_0.01"].astype(bool)])


def patch_mean(arr, r, c, h, valid):
    H, W = valid.shape
    sl = (slice(max(r - h, 0), min(r + h + 1, H)), slice(max(c - h, 0), min(c + h + 1, W)))
    v = valid[sl]
    if not v.any():
        return float("nan")
    return float(arr[sl][v].mean())


# ---------------------------------------------------------------- Parts 1–4, per image
def _one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import adapters as AD
    from edge_pipeline import bundle_reader as BR
    from edge_pipeline import config as CF
    from edge_pipeline import cues as CU
    from edge_pipeline import labels as LB
    from edge_pipeline import linking as LK
    from edge_pipeline import linking_v2 as L2
    from edge_pipeline import pipeline as PL
    from edge_pipeline import region_eval as RV
    from edge_pipeline import regions as RE
    from edge_pipeline import regions_v4 as R4
    from edge_pipeline import split_trace as ST
    from edge_pipeline.provenance import LOCK
    setname, stem, ibm, man_sha = job
    split = SRC.split_of(stem)
    if split not in ("train", "val"):
        raise SystemExit(f"{stem}: split {split} refused")
    prm = CF.load(SRC.ROOT / "configs" / "working_default_regions_v1.yaml").policy.regions.builder
    ev, g0, prov = AD.load(setname, stem)
    units, _ = RE.load_s1(stem, prm, prov["inputs"])
    b = BR.read_bundle(V1, stem, expect_env_hash=file_sha256(LOCK))
    if not np.array_equal(b["region"]["s1_units"], units):
        raise SystemExit(f"{stem}: bundle s1_units differ from the S1 cache")
    s2 = b["region"]["s2"].astype(np.int32)
    rag = b["region"]["rag"]
    reg_of = ST.region_of_units(units, s2)
    im, _, _, _ = PL.region_inputs(setname, stem, ev, g0, prm)
    core = RE.unit_core(units, im, prm)
    K = int(units.max())
    N = LK.nodes(units, im, prm, {k: RE.stats_of(im, core[k]) for k in range(1, K + 1)}, core)
    H, W = units.shape
    # Part 1: states
    syn = SYN / f"{stem}.npz"
    with np.load(syn) as z:
        prob = z["prob"].astype(np.float32)
    if prob.shape != units.shape:
        raise SystemExit(f"{stem}: shadow map shape {prob.shape} differs from the image {units.shape}")
    pu = L2.unit_prob(prob, core, K)
    st = L2.states(pu)
    st[0] = 0
    area = N.area
    a_min = prm.A_min_frac * units.size
    part = (N.core_n > 0) & np.isfinite(N.tg) & np.all(np.isfinite(N.level), 1)
    part[0] = False
    anch = part & (area >= a_min)
    ids = np.flatnonzero(part)
    pos = -np.ones(K + 1, np.int64)
    pos[ids] = np.arange(len(ids))
    valid_px = np.bincount(units.ravel(), weights=im.valid.ravel().astype(float), minlength=K + 1)
    summ = dict(n_units=K, n_part=int(part.sum()), n_anch=int(anch.sum()), n_regions=int(s2.max()),
                states={nm: dict(units=int((st[1:] == k).sum()), part=int((st[part] == k).sum()), anch=int((st[anch] == k).sum()),
                                 valid_px=float(valid_px[1:][st[1:] == k].sum())) for k, nm in STATE_NAME.items()},
                valid_px=float(valid_px[1:].sum()), cfg={})
    rr = R4.load_rho(stem)
    rho, anchor = float(rr["rho"]), float(rr["anchor"])
    summ["rho"], summ["anchor_med"] = rho, anchor
    # cannot-links
    marked = load_marked(stem, man_sha)
    lab, _ = CU.contours(ev.get("step.raw"))
    cut = L2.marked_edges(units, rag, lab, marked, RE.gamma_triples)
    ks = rag[:, 4].astype(bool)
    summ["edges"] = dict(n=int(len(rag)), keep_split=int(ks.sum()), marked=int(cut.sum()), marked_only=int((cut & ~ks).sum()))
    cu = np.c_[rag[:, 0], rag[:, 1]].astype(np.int64)[ks | cut]
    cu = cu[(pos[cu[:, 0]] >= 0) & (pos[cu[:, 1]] >= 0)]
    cannot_idx = np.c_[pos[cu[:, 0]], pos[cu[:, 1]]]
    # pairs
    ann, _ = LB.v11_file(stem)
    dp = []
    for p in ann["pairs"]:
        if p["type"] == "d" and d_kind(p):
            q = LB.q_from_v11(p, stem)
            dp.append(dict(t=q["t"], type=d_kind(p), q=q, w4=1.0, illum=p.get("illumination")))
    P = [dict(p) for p in ibm] + dp
    ang = LB.angle_classes(setname, stem, P)
    lum = im.p.reshape(H, W, 3).mean(-1)
    recs = []
    for p in P:
        q = p["q"]
        ar, ac, br, bc = (int(round(float(q[k]))) for k in ("a_row", "a_col", "b_row", "b_col"))
        ha, hb = int(q["half_a"]), int(q["half_b"])
        ua, ub = RV.end_label(units, ar, ac, ha), RV.end_label(units, br, bc, hb)
        la, lb_ = patch_mean(lum, ar, ac, ha, im.valid), patch_mean(lum, br, bc, hb, im.valid)
        pa, pb = patch_mean(prob, ar, ac, ha, im.valid), patch_mean(prob, br, bc, hb, im.valid)
        if np.isfinite(la) and np.isfinite(lb_):
            dark = "a" if la <= lb_ else "b"
        else:
            dark = None
        sa = int(st[ua]) if ua > 0 else 0
        sb = int(st[ub]) if ub > 0 else 0
        r = dict(t=p["t"], type=p["type"], w4=float(p["w4"]), cls=ang[p["t"]][1], illum=p.get("illum"),
                 ra=RV.end_label(s2, ar, ac, ha), rb=RV.end_label(s2, br, bc, hb), ua=ua, ub=ub, g={}, direct={})
        if dark is not None:
            r["dark_state"], r["bright_state"] = (sa, sb) if dark == "a" else (sb, sa)
            r["dark_pstate"], r["bright_pstate"] = ((L2.state_of_value(pa), L2.state_of_value(pb)) if dark == "a"
                                                   else (L2.state_of_value(pb), L2.state_of_value(pa)))
            r["dark_unit"], r["bright_unit"] = (ua, ub) if dark == "a" else (ub, ua)
        recs.append(r)
    # reference: Phase 8b's pick, taken to unit level
    rg8 = np.load(REF8B / f"{stem}.npz")["region_group"].astype(np.int64)
    ug8 = rg8[reg_of]
    ug8[0] = 0
    sizes8 = np.bincount(ug8[1:])
    for r in recs:
        r["g"]["ref8b"] = bool(r["ua"] > 0 and r["ub"] > 0 and ug8[r["ua"]] == ug8[r["ub"]])
    summ["cfg"]["ref8b"] = group_summary(ug8, units, reg_of, st, anch, valid_px)
    # Parts 2–3 per config
    lv, isd, cov, nz, tg = N.level[ids], N.isd[ids], N.cov[ids], N.noise[ids], N.tg[ids]
    stp, anp = st[ids], anch[ids]

    def bright(v, nvec):
        return L2.block_brightness(core[int(ids[v])], im.p, nvec, W)
    (OUT / "state").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "state" / f"{stem}.npz", units=units.astype(np.int32), unit_prob=pu, unit_state=st,
                        participating=part, anchoring=anch)
    for tc, dl in GRID:
        nm = cname(tc, dl)
        d, kind, dpar, nbar, info = L2.distance_matrix(lv, isd, cov, nz, tg, stp, anp, prm, prm.floor, tc, dl, rho, anchor, cannot_idx)
        g_pre, g_post, rounds = L2.validate(d, kind, stp, lv, nbar, bright, anchor, anp)
        out = {}
        for tag, gg in (("pre", g_pre), ("post", g_post)):
            ug = np.zeros(K + 1, np.int64)
            ug[ids] = gg + 1
            nxt = int(ug.max()) + 1
            for k in np.flatnonzero(~part[1:]) + 1:
                ug[k] = nxt
                nxt += 1
            out[tag] = ug
        # units leaving groups in validation
        szp = np.bincount(out["pre"][1:])
        szq = np.bincount(out["post"][1:])
        in_pre = szp[out["pre"][1:]] > 1
        in_post = szq[out["post"][1:]] > 1
        d2 = OUT / "groups" / nm
        d2.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d2 / f"{stem}.npz", unit_group=out["post"].astype(np.int32), unit_group_pre=out["pre"].astype(np.int32),
                            unit_state=st, anchoring=anch)
        summ["cfg"][nm] = dict(info, validation_rounds=rounds, validation_removed=int(sum(rounds)),
                               units_leaving=int((in_pre & ~in_post).sum()),
                               pre=group_summary(out["pre"], units, reg_of, st, anch, valid_px),
                               post=group_summary(out["post"], units, reg_of, st, anch, valid_px))
        for r in recs:
            ok = r["ua"] > 0 and r["ub"] > 0
            for tag in ("pre", "post"):
                r["g"][f"{nm}/{tag}"] = bool(ok and out[tag][r["ua"]] == out[tag][r["ub"]])
            if ok and r["ua"] != r["ub"] and pos[r["ua"]] >= 0 and pos[r["ub"]] >= 0:
                i, j = pos[r["ua"]], pos[r["ub"]]
                r["direct"][nm] = [bool(d[i, j] <= 1), int(kind[i, j])]
    return dict(set=setname, stem=stem, split=split, recs=recs, summ=summ, syn_sha256=file_sha256(syn))


def group_summary(ug, units, reg_of, st, anch, valid_px):
    K = len(ug) - 1
    sizes = np.bincount(ug[1:])
    multi = sizes[ug[1:]] > 1
    regs = {}
    for k in np.flatnonzero(multi) + 1:
        regs.setdefault(int(ug[k]), set()).add(int(reg_of[k]))
    span = {g for g, s in regs.items() if len(s) >= 2}
    touched = set()
    for g in span:
        touched |= regs[g]
    ls_groups = 0
    for g in regs:
        mem = np.flatnonzero(ug == g)
        sts = set(st[mem].tolist())
        if 1 in sts and 2 in sts:
            ls_groups += 1
    return dict(n_multi_groups=int((sizes[1:] > 1).sum()), units_in_multi=int(multi.sum()),
                valid_px_in_multi=float(valid_px[1:][multi].sum()), groups_spanning_regions=len(span),
                regions_touched=len(touched), lit_shadow_groups=ls_groups)


# ---------------------------------------------------------------- aggregation
def sp_reg(r):
    return r["ra"] > 0 and r["rb"] > 0 and r["ra"] != r["rb"]


def sp_unit(r):
    return r["ua"] > 0 and r["ub"] > 0 and r["ua"] != r["ub"]


def metrics(res, ck):
    G = lambda r: r["g"][ck]
    T = lambda *ts, cls=None, pop=sp_reg: (lambda r: r["type"] in ts and pop(r) and (cls is None or r["cls"] == cls))
    out = dict(m_fl_w=rate(res, T("m"), G, True), m_fl_u=rate(res, T("m"), G, False),
               dL_fl=rate(res, T("d_L"), G, False), pooled_fl=rate(res, T("m", "d_L"), G, False),
               dR_cov=rate(res, T("d_R"), G, False), b_fl_w=rate(res, T("b"), G, True),
               i_cov_w=rate(res, T("i"), G, True), i_cov_u=rate(res, T("i"), G, False),
               i_cov_w_unitpop=rate(res, T("i", pop=sp_unit), G, True), i_cov_u_unitpop=rate(res, T("i", pop=sp_unit), G, False),
               m_fl_w_unitpop=rate(res, T("m", pop=sp_unit), G, True), pooled_fl_unitpop=rate(res, T("m", "d_L", pop=sp_unit), G, False),
               dR_cov_unitpop=rate(res, T("d_R", pop=sp_unit), G, False))
    ls = lambda r: r["type"] == "i" and sp_unit(r) and r.get("dark_state") == 2 and r.get("bright_state") == 1
    out["i_cov_w_litshadow"] = rate(res, ls, G, True)
    out["i_cov_u_litshadow"] = rate(res, ls, G, False)
    ls_reg = lambda r: ls(r) and sp_reg(r)
    out["i_cov_w_litshadow_regpop"] = rate(res, ls_reg, G, True)
    out["i_cov_u_litshadow_regpop"] = rate(res, ls_reg, G, False)
    for c in ("lightness", "chromatic"):
        out[f"m_fl_w_{c}"] = rate(res, T("m", cls=c), G, True)
        out[f"m_fl_u_{c}"] = rate(res, T("m", cls=c), G, False)
        out[f"dL_fl_{c}"] = rate(res, T("d_L", cls=c), G, False)
        out[f"dR_cov_{c}"] = rate(res, T("d_R", cls=c), G, False)
        out[f"i_cov_w_{c}"] = rate(res, T("i", cls=c), G, True)
    for il in ("same", "different"):
        out[f"dR_cov_illum_{il}"] = rate(res, lambda r, il=il: T("d_R")(r) and r.get("illum") == il, G, False)
    fl = [r for R in res for r in R["recs"] if T("m", "d_L")(r) and G(r)]
    ls_pair = lambda r: {r.get("dark_state"), r.get("bright_state")} == {1, 2}
    out["dL_fl_count"] = sum(1 for r in fl if r["type"] == "d_L")
    out["m_fl_count"] = sum(1 for r in fl if r["type"] == "m")
    out["fl_litshadow"] = dict(m=sum(1 for r in fl if r["type"] == "m" and ls_pair(r)), d_L=sum(1 for r in fl if r["type"] == "d_L" and ls_pair(r)))
    out["dL_fl_examples"] = [dict(stem=R["stem"], t=r["t"], cls=r["cls"]) for R in res for r in R["recs"] if T("d_L")(r) and G(r)]
    return out


def part1_tables(res):
    out = {}
    pops = dict(i=lambda r: r["type"] == "i", m_lightness=lambda r: r["type"] == "m" and r["cls"] == "lightness",
                m_chromatic=lambda r: r["type"] == "m" and r["cls"] == "chromatic")
    for nm, f in pops.items():
        R = [r for X in res for r in X["recs"] if f(r) and "dark_state" in r]
        tab = {}
        for key in ("unit", "patch"):
            ds, bs = ("dark_state", "bright_state") if key == "unit" else ("dark_pstate", "bright_pstate")
            cells = {}
            for a in (0, 1, 2, 3):
                for b_ in (0, 1, 2, 3):
                    sel = [r for r in R if r[ds] == a and r[bs] == b_]
                    if sel:
                        cells[f"{STATE_NAME.get(a, 'none')}|{STATE_NAME.get(b_, 'none')}"] = dict(n=len(sel), w=float(sum(r["w4"] for r in sel)))
            tab[key] = dict(cells=cells,
                            dark_shadowed=dict(w=rate(res, lambda r: f(r) and "dark_state" in r, lambda r: r[ds] == 2, True),
                                               u=rate(res, lambda r: f(r) and "dark_state" in r, lambda r: r[ds] == 2, False)),
                            dark_shadowed_bright_lit=dict(w=rate(res, lambda r: f(r) and "dark_state" in r, lambda r: r[ds] == 2 and r[bs] == 1, True),
                                                          u=rate(res, lambda r: f(r) and "dark_state" in r, lambda r: r[ds] == 2 and r[bs] == 1, False)))
        out[nm] = dict(n=len(R), **tab)
    S = {}
    for k in ("n_units", "n_part", "n_anch"):
        S[k] = int(sum(X["summ"][k] for X in res))
    S["states"] = {nm: {k: float(sum(X["summ"]["states"][nm][k] for X in res)) for k in ("units", "part", "anch", "valid_px")} for nm in STATE_NAME.values()}
    S["valid_px"] = float(sum(X["summ"]["valid_px"] for X in res))
    out["units"] = S
    return out


def subsets(res):
    return dict(train=[r for r in res if r["split"] == "train"], val=[r for r in res if r["split"] == "val"],
                **{"42": [r for r in res if r["set"] != SRC.FRESH_SET], "38": [r for r in res if r["set"] == SRC.FRESH_SET]},
                all=res)


def cmd_run(a):
    T = labels()
    man = marks_manifest_sha()
    res = pool(_one, [(s, st, T[(s, st)], man) for s, st in SRC.jobs_42() + SRC.jobs_38()], a.workers)
    sub = subsets(res)
    names = [cname(*g) for g in GRID]
    keys = ["ref8b"] + [f"{nm}/{t}" for nm in names for t in ("pre", "post")]
    tabs = {sp: {k: metrics(R, k) for k in keys} for sp, R in sub.items()}
    tr = tabs["train"]
    adm = [nm for nm in names if tr[f"{nm}/post"]["pooled_fl"]["value"] <= FL_MAX and tr[f"{nm}/post"]["dL_fl_count"] <= DL_MAX]
    order = {cname(*g): g for g in GRID}
    adm.sort(key=lambda nm: (-tr[f"{nm}/post"]["dR_cov"]["value"], -tr[f"{nm}/post"]["i_cov_w"]["value"], order[nm][0], order[nm][1]))
    pick = adm[0] if adm else None
    conf = {}
    for nm in names:
        V = tabs["val"][f"{nm}/post"]
        conf[nm] = dict(pooled_ok=V["pooled_fl"]["value"] <= FL_MAX, dL_ok=V["dL_fl_count"] <= DL_MAX, dR_ci_lo=V["dR_cov"]["ci95"][0],
                        confirmed=bool(V["pooled_fl"]["value"] <= FL_MAX and V["dL_fl_count"] <= DL_MAX and V["dR_cov"]["ci95"][0] > 0))
    groups = {sp: {k: {f: float(sum((X["summ"]["cfg"][k.split("/")[0]] if k == "ref8b" else X["summ"]["cfg"][k.split("/")[0]][k.split("/")[1]])[f] for X in R))
                       for f in ("n_multi_groups", "units_in_multi", "valid_px_in_multi", "groups_spanning_regions", "regions_touched", "lit_shadow_groups")}
                   for k in keys} for sp, R in sub.items()}
    for sp, R in sub.items():
        vp = sum(X["summ"]["valid_px"] for X in R)
        nu = sum(X["summ"]["n_units"] for X in R)
        nr = sum(X["summ"]["n_regions"] for X in R)
        for k in keys:
            g = groups[sp][k]
            g["share_units_in_multi"] = g["units_in_multi"] / nu
            g["share_px_in_multi"] = g["valid_px_in_multi"] / vp
            g["share_regions_touched"] = g["regions_touched"] / nr
    links = {sp: {nm: {f: int(sum(X["summ"]["cfg"][nm][f] for X in R)) for f in ("cand_same", "cand_ls", "bound_removed", "cannot_removed",
                                                                                "validation_removed", "units_leaving")} for nm in names} for sp, R in sub.items()}
    direct = {}
    for nm in names:
        dd = {}
        for t in ("d_R", "d_L", "m", "i"):
            R = [r for X in res for r in X["recs"] if r["type"] == t and nm in r["direct"]]
            dd[t] = dict(n=len(R), pass_same=sum(1 for r in R if r["direct"][nm][0] and r["direct"][nm][1] == 1),
                         pass_ls=sum(1 for r in R if r["direct"][nm][0] and r["direct"][nm][1] == 2))
        direct[nm] = dd
    S = dict(n_images={sp: len(R) for sp, R in sub.items()}, configs=names, admissible=adm, pick=pick, confirmation=conf,
             part1={sp: part1_tables(R) for sp, R in sub.items()}, tables=tabs, groups=groups, links=links, direct_unit_links=direct,
             edges={k: int(sum(X["summ"]["edges"][k] for X in res)) for k in ("n", "keep_split", "marked", "marked_only")},
             rho_undefined=[X["stem"] for X in res if not np.isfinite(X["summ"]["rho"])],
             inputs=dict(marks_manifest_sha256=man, synshadow_sha256={X["stem"]: X["syn_sha256"] for X in res}))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "records.json").write_text(json.dumps([{k: X[k] for k in ("set", "stem", "split", "recs")} for X in res], default=float))
    txt = json.dumps(S, indent=1, default=float)
    (OUT / "part1_4.json").write_text(txt)
    (OUT / "part1_4.md").write_text(render(S, hashlib.sha256(txt.encode()).hexdigest()))
    print(json.dumps(dict(pick=pick, admissible=adm, confirmation=conf), indent=1, default=float))


def f3(d):
    return f"{d['value']:.3f} [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]"


def render(S, sha):
    L = ["# Phase 8k: linking v2 (unit-level groups joining lit and shadowed parts)", "", f"part1_4.json SHA-256 `{sha}`.", "",
         "## Part 1: unit states (SynShadow; lit ≤ 0.3, shadowed ≥ 0.7)", ""]
    for sp in ("42", "38", "train", "val"):
        U = S["part1"][sp]["units"]
        L.append(f"- **{sp}:** units {U['n_units']} (participating {U['n_part']}, anchoring {U['n_anch']}). " + "; ".join(
            f"{nm} {v['units']:.0f} units ({v['units'] / U['n_units']:.3f}), anchoring {v['anch']:.0f} ({v['anch'] / U['n_anch']:.3f}), px {v['valid_px'] / U['valid_px']:.3f}"
            for nm, v in U["states"].items()))
    L += ["", "| set | population | n | dark end shadowed (w) | (count) | dark shadowed & bright lit (w) | (count) | patch-level dark shadowed (w) |",
          "|---|---|---|---|---|---|---|---|"]
    for sp in ("42", "38", "train", "val"):
        for pop in ("i", "m_lightness", "m_chromatic"):
            X = S["part1"][sp][pop]
            L.append(f"| {sp} | {pop} | {X['n']} | {f3(X['unit']['dark_shadowed']['w'])} | {X['unit']['dark_shadowed']['u']['value']:.3f} | "
                     f"{f3(X['unit']['dark_shadowed_bright_lit']['w'])} | {X['unit']['dark_shadowed_bright_lit']['u']['value']:.3f} | "
                     f"{f3(X['patch']['dark_shadowed']['w'])} |")
    L += ["", "Shadow pairs (i), dark|bright unit-state cells (count / weight), all 80:", ""]
    for k, v in sorted(S["part1"]["all"]["i"]["unit"]["cells"].items(), key=lambda kv: -kv[1]["w"]):
        L.append(f"- {k}: {v['n']} / {v['w']:.1f}")
    L += ["", "## Part 2: links and cannot-links (all 80)", "",
          f"RAG edges {S['edges']['n']}: keep_split {S['edges']['keep_split']}, across a marked contour {S['edges']['marked']} "
          f"({S['edges']['marked_only']} not already keep_split). ρ undefined: {S['rho_undefined'] or 'none'}.", "",
          "| config | candidate same-light links | candidate lit–shadow links | cut by the bound | cut by cannot-links | removed by validation | units leaving groups |",
          "|---|---|---|---|---|---|---|"]
    for nm in S["configs"]:
        x = S["links"]["all"][nm]
        L.append(f"| {nm} | {x['cand_same']} | {x['cand_ls']} | {x['bound_removed']} | {x['cannot_removed']} | {x['validation_removed']} | {x['units_leaving']} |")
    L += ["", "Direct unit links on pair ends (ends in different participating units): passes same-light / lit–shadow of n:", ""]
    for nm in S["configs"]:
        L.append(f"- {nm}: " + "; ".join(f"{t} {v['pass_same']} / {v['pass_ls']} of {v['n']}" for t, v in S["direct_unit_links"][nm].items()))
    L += ["", f"## Part 4: selection (train): **pick {S['pick']}**; admissible: {', '.join(S['admissible']) or 'none'}", ""]
    for nm, c in S["confirmation"].items():
        L.append(f"- {nm} on val: pooled ≤ {FL_MAX}: {c['pooled_ok']}; d_L ≤ {DL_MAX}: {c['dL_ok']}; d_R coverage CI low {c['dR_ci_lo']:.3f}; "
                 f"**confirmed {c['confirmed']}**")
    keys = ["ref8b"] + [f"{nm}/{t}" for nm in S["configs"] for t in ("pre", "post")]
    for sp in ("train", "val", "42", "38"):
        L += ["", f"### {sp} ({S['n_images'][sp]} images); pairs with ends in different S2 regions", "",
              "| groups | pooled FL m ∪ d_L | m FL (w) | m FL lightness / chromatic (w) | d_L FL (count) | FL lit–shadow m / d_L | d_R coverage | d_R same / different light | "
              "shadow pairs (w) | shadow pairs (count) | shadow pairs, ends in different units (w) | lit+shadowed units grouped (w; dark shadowed, bright lit; different units) | "
              "same, ends in different regions (w) | b FL (w) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k in keys:
            M = S["tables"][sp][k]
            L.append(f"| {k} | {f3(M['pooled_fl'])} | {f3(M['m_fl_w'])} | {M['m_fl_w_lightness']['value']:.3f} / {M['m_fl_w_chromatic']['value']:.3f} | "
                     f"{M['dL_fl']['value']:.3f} ({M['dL_fl_count']}) | {M['fl_litshadow']['m']} / {M['fl_litshadow']['d_L']} | {f3(M['dR_cov'])} | "
                     f"{M['dR_cov_illum_same']['value']:.3f} (n {M['dR_cov_illum_same']['n']}) / {M['dR_cov_illum_different']['value']:.3f} (n {M['dR_cov_illum_different']['n']}) | "
                     f"{f3(M['i_cov_w'])} | {M['i_cov_u']['value']:.3f} | {f3(M['i_cov_w_unitpop'])} (n {M['i_cov_w_unitpop']['n']}) | "
                     f"{f3(M['i_cov_w_litshadow'])} (n {M['i_cov_w_litshadow']['n']}) | {f3(M['i_cov_w_litshadow_regpop'])} (n {M['i_cov_w_litshadow_regpop']['n']}) | {M['b_fl_w']['value']:.3f} |")
        L += ["", "| groups | multi-unit groups | units in them (share) | valid px share | groups spanning ≥ 2 regions | regions touched (share) | groups with lit and shadowed units |",
              "|---|---|---|---|---|---|---|"]
        for k in keys:
            g = S["groups"][sp][k]
            L.append(f"| {k} | {g['n_multi_groups']:.0f} | {g['units_in_multi']:.0f} ({g['share_units_in_multi']:.3f}) | {g['share_px_in_multi']:.3f} | "
                     f"{g['groups_spanning_regions']:.0f} | {g['regions_touched']:.0f} ({g['share_regions_touched']:.3f}) | {g['lit_shadow_groups']:.0f} |")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- Part 5
def _p5_one(job):
    from edge_pipeline import bundle_reader as BR
    from edge_pipeline import linking_v2 as L2
    from edge_pipeline.provenance import LOCK
    setname, stem, gdirs = job
    sys.path.insert(0, str(SRC.ROOT.parent / "metrics"))
    from core import config as KC
    from core import io as IO
    lI = IO.load_image(KC.load_config(), stem)["lI"].astype(np.float64)
    z = np.load(OUT / "state" / f"{stem}.npz")
    units, st, anch = z["units"].astype(np.int64), z["unit_state"], z["anchoring"]
    K = int(units.max())
    s2v1 = BR.read_bundle(V1, stem, expect_env_hash=file_sha256(LOCK))["region"]["s2"]
    G3 = np.ones(3) / np.sqrt(3)
    out = {}
    for sol, (run, bdir) in SOLUTIONS.items():
        b = BR.read_bundle(bdir, stem, expect_env_hash=file_sha256(LOCK))
        r = b["region"]
        if not np.array_equal(r["s2"], s2v1):
            raise SystemExit(f"{stem}: {sol} bundle s2 differs from regions v1")
        el = ~(r["mask/band"].astype(bool) | r["mask/sky"].astype(bool) | r["mask/saturated"].astype(bool) | r["mask/small"].astype(bool))
        x = np.load(RUNS / run / f"{stem}.npz")["x"].astype(np.float64)
        n = b["isd"].astype(np.float64)
        logL = x[0][..., None] * n + x[1][..., None] * G3
        lR = lI - logL
        lab = units[el]
        cnt = np.bincount(lab, minlength=K + 1)
        mean = np.stack([np.bincount(lab, weights=lR[el][:, c], minlength=K + 1) for c in range(3)], 1) / np.maximum(cnt, 1)[:, None]
        per = {}
        for gname, gd in gdirs.items():
            ug = np.load(gd / f"{stem}.npz")["unit_group"].astype(np.int64) if gname != "ref8b" else None
            if ug is None:
                from edge_pipeline import split_trace as ST
                rg8 = np.load(REF8B / f"{stem}.npz")["region_group"].astype(np.int64)
                ug = rg8[ST.region_of_units(units.astype(np.int32), s2v1.astype(np.int32))]
                ug[0] = 0
            o = np.full(K + 1, np.nan)
            kind = np.zeros(K + 1, np.int8)
            for g in np.unique(ug[1:]):
                mem = np.flatnonzero(ug == g)
                mem = mem[mem > 0]
                mem = mem[cnt[mem] > 0]
                an = mem[anch[mem]]
                if len(mem) < 2 or not len(an):
                    continue
                c = L2.weiszfeld(mean[an], cnt[an].astype(float))
                o[mem] = np.sqrt(((mean[mem] - c) ** 2).mean(1))
                sts = set(st[mem].tolist())
                kind[mem] = 2 if (1 in sts and 2 in sts) else 1
            per[gname] = dict(o=o, kind=kind)
        out[sol] = dict(per=per, cnt=cnt)
    rows = {}
    for sol, X in out.items():
        rows[sol] = {}
        for gname, Y in X["per"].items():
            m = np.isfinite(Y["o"])
            m[0] = False
            ks = np.flatnonzero(m)
            rows[sol][gname] = dict(o=Y["o"][ks].tolist(), w=X["cnt"][ks].tolist(), state=st[ks].tolist(), kind=Y["kind"][ks].tolist(),
                                    anch=anch[ks].tolist(), unit=ks.tolist())
    return dict(set=setname, stem=stem, split=SRC.split_of(stem), rows=rows)


def wq(v, w, q):
    v, w = np.asarray(v, float), np.asarray(w, float)
    if not len(v):
        return float("nan")
    o = np.argsort(v)
    cw = np.cumsum(w[o]) / w.sum()
    return float(v[o][np.searchsorted(cw, q)])


def dist(v, w):
    if not len(v):
        return dict(n=0)
    return dict(n=len(v), median=float(np.median(v)), q25=float(np.percentile(v, 25)), q75=float(np.percentile(v, 75)),
                p90=float(np.percentile(v, 90)), w_median=wq(v, w, 0.5), w_p90=wq(v, w, 0.9))


def cmd_part5(a):
    S1 = json.loads((OUT / "part1_4.json").read_text())
    pick = S1["pick"]
    gdirs = {"ref8b": None}
    if pick:
        gdirs[pick] = OUT / "groups" / pick
    jobs = [(s, st, gdirs) for s, st in SRC.jobs_42() + SRC.jobs_38()]
    res = pool(_p5_one, jobs, a.workers)
    recs = {X["stem"]: X["recs"] for X in json.loads((OUT / "records.json").read_text())}
    S = dict(pick=pick, d2_recorded=D2_RECORDED, solutions={})
    for sol in SOLUTIONS:
        S["solutions"][sol] = {}
        for gname in gdirs:
            T = {}
            for spn, R in subsets(res).items():
                o, w, s_, k_ = [], [], [], []
                for X in R:
                    Y = X["rows"][sol][gname]
                    o += Y["o"]; w += Y["w"]; s_ += Y["state"]; k_ += Y["kind"]
                o, w, s_, k_ = map(np.asarray, (o, w, s_, k_))
                T[spn] = dict(all=dist(o, w), **{f"state_{STATE_NAME[k]}": dist(o[s_ == k], w[s_ == k]) for k in STATE_NAME},
                              group_litshadow=dist(o[k_ == 2], w[k_ == 2]), group_samelight=dist(o[k_ == 1], w[k_ == 1]))
            # pair-level: grouped split pairs, mean demand of the two end units
            key = "ref8b" if gname == "ref8b" else f"{gname}/post"
            pp = {}
            for X in res:
                Y = X["rows"][sol][gname]
                od = dict(zip(Y["unit"], Y["o"]))
                for r in recs[X["stem"]]:
                    if sp_reg(r) and r["g"].get(key) and r["ua"] in od and r["ub"] in od:
                        pp.setdefault(r["type"], []).append((od[r["ua"]] + od[r["ub"]]) / 2)
            T["pairs"] = {t: dict(n=len(v), median=float(np.median(v)), p90=float(np.percentile(v, 90))) for t, v in pp.items()}
            S["solutions"][sol][gname] = T
    txt = json.dumps(S, indent=1, default=float)
    (OUT / "part5.json").write_text(txt)
    L = ["# Phase 8k Part 5: the anchor's demand", "", f"part5.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`.",
         f"Pick: {pick}. D2 recorded (Phase 7l Part H; D2's jointly solved anchors vs D1's lighting, regions): median {D2_RECORDED['median']}, p90 {D2_RECORDED['p90']}.", ""]
    for sol, Y in S["solutions"].items():
        L += [f"## {sol}", "", "| groups | set | units | median | q25–q75 | p90 | px-weighted median / p90 | lit | shadowed | uncertain | lit–shadow groups | same-light groups |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for gname, T in Y.items():
            for spn in ("42", "38", "train", "val", "all"):
                D = T[spn]
                if not D["all"]["n"]:
                    L.append(f"| {gname} | {spn} | 0 | | | | | | | | | |")
                    continue
                md = lambda k: (f"{D[k]['median']:.3f} (n {D[k]['n']})" if D[k]["n"] else "–")
                L.append(f"| {gname} | {spn} | {D['all']['n']} | {D['all']['median']:.3f} | {D['all']['q25']:.3f}–{D['all']['q75']:.3f} | {D['all']['p90']:.3f} | "
                         f"{D['all']['w_median']:.3f} / {D['all']['w_p90']:.3f} | {md('state_lit')} | {md('state_shadowed')} | {md('state_uncertain')} | "
                         f"{md('group_litshadow')} | {md('group_samelight')} |")
            L.append(f"| {gname} | grouped split pairs, mean end demand | " + "; ".join(f"{t}: median {v['median']:.3f}, p90 {v['p90']:.3f} (n {v['n']})" for t, v in sorted(T["pairs"].items())) + " | | | | | | | | | |")
        L.append("")
    (OUT / "part5.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("run", "part5"))
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    dict(run=cmd_run, part5=cmd_part5)[a.cmd](a)


if __name__ == "__main__":
    main()
