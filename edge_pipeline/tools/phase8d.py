#!/usr/bin/env python3
"""Phase 8d (parallel, revised scope; CPU only; train + val only): Part Q diagnostics and region builder v4 variants
V1 / V2 / V3. Definitions: METRICS.md "Phase 8d (parallel)". Outputs under outputs/phase8d_rev/.

    edge_pipeline/run_cpu.sh tools/phase8d.py configs                # the 33 variant configs (11 x 3 arms)
    edge_pipeline/run_cpu.sh tools/phase8d.py q1      [--workers 24] # Q1 on regions v1
    edge_pipeline/run_cpu.sh tools/phase8d.py q2      [--workers 24] # Q2: label-free rho cache, then its evaluation
    edge_pipeline/run_cpu.sh tools/phase8d.py s1      [--workers 24] # V1 S1 caches (tau_g 0.05, 0.10; edges env)
    edge_pipeline/run_cpu.sh tools/phase8d.py eval    [--workers 24] # every variant against v1 and v3 (beta 4)
    edge_pipeline/run_cpu.sh tools/phase8d.py bundles [--workers 20] # 11 variants x 3 arms x 80, gated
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
from phase8a_regions_v2 import paired, rate, single_thread_workers  # noqa: E402
from phase8b_regions import CLASSES, class_rates, fm_rates, labels, pool, sets_of  # noqa: E402
from edge_pipeline import cues as CU  # noqa: E402
from edge_pipeline import harness as HA  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import file_sha256  # noqa: E402

OUT = SRC.OUT / "phase8d_rev"
RHO = OUT / "rho"
V1CFG = SRC.ROOT / "configs" / "working_default_regions_v1.yaml"
V1B = SRC.OUT / "bundles" / "working_default_regions_v1"
TRACE = SRC.OUT / "phase8b" / "trace" / "records.json"
CFG_DIR = SRC.ROOT / "configs" / "phase8d"
ARMS = ("working_default", "working_default_nolap", "illum_only")
TAU_G = (0.05, 0.1)
DELTA_RHO = (0.5, 1.0)
CREATED = "2026-11-28T00:00:00"


def variants():
    """name -> (s1_tau_g, merge_rule, v3_delta_rho)."""
    v = {f"V1_tg{t:g}": (t, "constrained", None) for t in TAU_G}
    for s1 in (None,) + TAU_G:
        tag = "s1v1" if s1 is None else f"tg{s1:g}"
        v[f"V2_{tag}"] = (s1, "tiered", None)
        for d in DELTA_RHO:
            v[f"V3_{tag}_dr{d:g}"] = (s1, "tiered", d)
    return v


def cfg_names():
    return [f"{a}_regions_v4_{n}" for a in ARMS for n in variants()]


def prm_of(base, name):
    import dataclasses
    t, mr, d = variants()[name]
    return dataclasses.replace(base, version="4.0", s1_tau_g=t, merge_rule=mr, v3_delta_rho=d)


# ---------------------------------------------------------------- configs
def cmd_configs(a):
    from edge_pipeline import config as CF
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
        src = (SRC.ROOT / "configs" / f"{arm}_regions_v1.yaml").read_text().splitlines()
        k = 0
        while k < len(src) and src[k].startswith("#"):
            k += 1
        for nm, (t, mr, d) in variants().items():
            name = f"{arm}_regions_v4_{nm}"
            out = [f"# {name}: {arm}_regions_v1 with region builder v4 variant {nm} (Phase 8d, parallel, revised scope). Not adopted."]
            seen = dict(name=0, source=0, version=0, sat=0)
            for ln in src[k:]:
                s = ln.strip()
                ind = ln[:len(ln) - len(ln.lstrip())]
                if s.startswith("name:"):
                    ln, seen["name"] = f"name: {name}", 1
                elif s.startswith("source: region_builder_v1"):
                    ln, seen["source"] = f"{ind}source: region_builder_v4             # region builder v4 (Phase 8d); a loss input only", 1
                elif s.startswith('version: "1.0"'):
                    ln, seen["version"] = ln.replace('"1.0"', '"4.0"', 1), 1
                out.append(ln)
                if s.startswith("sat_threshold:"):
                    out.append(f"{ind}merge_rule: {mr}")
                    if t is not None:
                        out.append(f"{ind}s1_tau_g: {t}")
                    if mr == "tiered":
                        out += [f"{ind}tier1_dpar: 0.1", f"{ind}tier2_step_cov: 0.5", f"{ind}step_px: 2.0", f"{ind}point_px: 4.0",
                                f"{ind}p1_depth_tol: 0.3", f"{ind}p2_dist: 5.0", f"{ind}p2_angle: 20.0", f"{ind}repair: true"]
                        if d is not None:
                            out.append(f"{ind}v3_delta_rho: {d}")
                    seen["sat"] = 1
            if not all(seen.values()):
                raise SystemExit(f"{arm}: template lines missing {seen}")
            (CFG_DIR / f"{name}.yaml").write_text("\n".join(out) + "\n")
    hs = {}
    for nm in cfg_names():
        cfg = CF.load(CFG_DIR / f"{nm}.yaml")
        cfg.validate()
        hs[nm] = CF.config_hash(cfg)
    assert len(set(hs.values())) == len(hs)
    for nm, h in hs.items():
        print(nm, h)
    print(f"{len(hs)} distinct config hashes")


# ---------------------------------------------------------------- Q1
def q1_rates(R, name="v1"):
    out = {}
    for g, sel in (("all", lambda r: r["type"] in ("m", "b")), ("m", lambda r: r["type"] == "m"), ("b", lambda r: r["type"] == "b"),
                   ("m_lightness", lambda r: r["type"] == "m" and r["cls"] == "lightness"), ("m_chromatic", lambda r: r["type"] == "m" and r["cls"] == "chromatic"),
                   ("b_lightness", lambda r: r["type"] == "b" and r["cls"] == "lightness"), ("b_chromatic", lambda r: r["type"] == "b" and r["cls"] == "chromatic"),
                   ("lightness", lambda r: r["type"] in ("m", "b") and r["cls"] == "lightness"),
                   ("chromatic", lambda r: r["type"] in ("m", "b") and r["cls"] == "chromatic")):
        out[g] = rate(R, lambda r, sel=sel: sel(r) and r["cfg"][name]["fm"], lambda r: r["cfg"][name]["s1_level"])
    return out


def _q1_one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import bundle_reader as BR
    from edge_pipeline import labels as LB
    from edge_pipeline import region_eval as RV
    from edge_pipeline.provenance import LOCK
    setname, stem, pairs = job
    b = BR.read_bundle(V1B, stem, expect_env_hash=file_sha256(LOCK))
    s1, s2 = b["region"]["s1_units"], b["region"]["s2"]
    ang = LB.angle_classes(setname, stem, pairs)
    recs = []
    for p in pairs:
        if p["type"] not in ("m", "b"):
            continue
        q = p["q"]
        ar, ac, br, bc = (int(round(float(q[k]))) for k in ("a_row", "a_col", "b_row", "b_col"))
        la, lb = RV.end_label(s2, ar, ac, int(q["half_a"])), RV.end_label(s2, br, bc, int(q["half_b"]))
        ua, ub = RV.end_label(s1, ar, ac, int(q["half_a"])), RV.end_label(s1, br, bc, int(q["half_b"]))
        fm = bool(la > 0 and la == lb)
        recs.append(dict(t=p["t"], type=p["type"], w4=p["w4"], cls=ang[p["t"]][1], cfg={"v1": dict(fm=fm, s1_level=bool(fm and ua > 0 and ua == ub))}))
    return dict(set=setname, stem=stem, recs=recs)


def render_q1(S, title):
    L = [f"# {title}", "", "Share of false-merged pairs (both ends in one S2 region) whose ends also share one S1 unit (S1-level); weighted [95% CI] (counts).", ""]
    for k, D in S.items():
        L += [f"## The {k}", "", "| config | " + " | ".join(next(iter(D.values())).keys()) + " |", "|" + "---|" * (1 + len(next(iter(D.values()))))]
        for nm, Q in D.items():
            L.append(f"| {nm} | " + " | ".join(f"{x['w']['value']:.3f} [{x['w']['ci95'][0]:.3f}, {x['w']['ci95'][1]:.3f}] (n {x['u']['n']}, {x['u']['value']:.3f})" for x in Q.values()) + " |")
        L.append("")
    return "\n".join(L) + "\n"


def cmd_q1(a):
    T = labels()
    res = pool(_q1_one, [(s, st, T[(s, st)]) for s, st in SRC.jobs_42() + SRC.jobs_38()], a.workers)
    S = {k: {"v1": q1_rates(R)} for k, R in sets_of(res).items()}
    OUT.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(S, indent=1, default=float)
    (OUT / "q1.json").write_text(txt)
    (OUT / "q1.md").write_text(render_q1(S, f"Phase 8d Q1: S1-level vs S2-level false merges (regions v1); q1.json SHA-256 {hashlib.sha256(txt.encode()).hexdigest()}"))
    print(json.dumps({k: {g: round(v['w']['value'], 3) for g, v in D["v1"].items()} for k, D in S.items()}, indent=1))


# ---------------------------------------------------------------- Q2
G3 = np.ones(3) / np.sqrt(3)
FPRS = (0.01, 0.02, 0.05)


def _rho_one(job):
    """Label-free: the contour points, their pair-scale depths, rho per image (K 1) and per group (K 3), the anchor along
    the image's median ISD. Written to rho/<stem>.npz / .json."""
    import cv2
    cv2.setNumThreads(1)
    SRC.ie_path()
    import annotate_pairs as AP
    import common as C
    import importance as IM
    from edge_pipeline import adapters as AD
    from edge_pipeline import bundle_reader as BR
    from edge_pipeline.provenance import LOCK
    setname, stem = job
    ev, _, _ = AD.load(setname, stem)
    img = C.load_rgb(AD.image_inputs(setname, stem)["image"])
    p, valid = C.log_rgb(img), C.valid_mask(img)
    isd = BR.read_bundle(V1B, stem, expect_env_hash=file_sha256(LOCK))["isd"].astype(np.float64)
    L4 = IM.smooth(IM.lum(img), 4.0)
    lab, ids = CU.contours(ev.get("step.raw"))
    rr, cc, kk = CU.sample_points(lab, ids)
    st = CU.point_steps(rr, cc, p, isd, valid, L4, AP.patch_stats)
    ok = np.array([x is not None for x in st], bool)
    depth = np.array([x[0] if x is not None else np.nan for x in st])
    dr = np.array([x[1][0] if x is not None else -1 for x in st], int)
    dc = np.array([x[1][1] if x is not None else -1 for x in st], int)
    dark = ok & (depth < 0)
    rho1 = CU.rho_fit(depth[dark])
    g = CU.normal_groups(ev.get("geom.n_hat"), ev.get("geom.normal_valid"), 3, valid.shape)
    gp = np.where(dark, g[np.clip(dr, 0, None), np.clip(dc, 0, None)], -1)
    rho3 = {str(k): (CU.rho_fit(depth[gp == k]) if (gp == k).sum() >= CU.GMM_MIN_N else (float("nan"), "too_few")) for k in range(3)}
    n_med = np.median(isd[valid], axis=0)
    n_med /= np.linalg.norm(n_med)
    anchor_med = float(np.percentile(p[valid].astype(np.float64) @ n_med, CU.ANCHOR_Q))
    RHO.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RHO / f"{stem}.npz", pr=rr[ok], pc=cc[ok], depth=depth[ok], contour=kk[ok], dark_r=dr[ok], dark_c=dc[ok], group3=gp[ok])
    info = dict(stem=stem, rho_K1=rho1, rho_K3=rho3, n_points=int(len(rr)), n_valid=int(ok.sum()), n_dark=int(dark.sum()),
                anchor_med=anchor_med, n_med=n_med.tolist(), npz_sha256=file_sha256(RHO / f"{stem}.npz"))
    (RHO / f"{stem}.json").write_text(json.dumps(info, indent=1, default=float))
    return stem


def _q2_pairs(job):
    import cv2
    cv2.setNumThreads(1)
    SRC.ie_path()
    import annotate_pairs as AP
    import common as C
    from edge_pipeline import adapters as AD
    from edge_pipeline import bundle_reader as BR
    from edge_pipeline import labels as LB
    from edge_pipeline.provenance import LOCK
    setname, stem, pairs = job
    info = json.loads((RHO / f"{stem}.json").read_text())
    ev, _, _ = AD.load(setname, stem)
    img = C.load_rgb(AD.image_inputs(setname, stem)["image"])
    p, valid = C.log_rgb(img), C.valid_mask(img)
    isd = BR.read_bundle(V1B, stem, expect_env_hash=file_sha256(LOCK))["isd"].astype(np.float64)
    g = CU.normal_groups(ev.get("geom.n_hat"), ev.get("geom.normal_valid"), 3, valid.shape)
    Pv = p[valid].astype(np.float64)
    bad = np.zeros(valid.shape, bool)
    ang = LB.angle_classes(setname, stem, pairs)
    out = []
    for pr in pairs:
        q = pr["q"]
        ar, ac, br, bc = (int(round(float(q[k]))) for k in ("a_row", "a_col", "b_row", "b_col"))
        ha, hb = int(q["half_a"]), int(q["half_b"])
        ma, na = AP.patch_stats(p, valid, bad, ar, ac, ha)[0], AP.patch_stats(isd, valid, bad, ar, ac, ha)[0]
        mb, nb = AP.patch_stats(p, valid, bad, br, bc, hb)[0], AP.patch_stats(isd, valid, bad, br, bc, hb)[0]
        rec = dict(t=pr["t"], type=pr["type"], w4=float(pr["w4"]), cls=ang[pr["t"]][1])
        if not all(np.all(np.isfinite(x)) for x in (ma, mb, na, nb)):
            out.append(rec | dict(valid=False))
            continue
        nbar = na / np.linalg.norm(na) + nb / np.linalg.norm(nb)
        nbar /= np.linalg.norm(nbar)
        a_dark = ma.mean() <= mb.mean()
        dark, bright = (ma, mb) if a_dark else (mb, ma)
        dr, dc, dh = (ar, ac, ha) if a_dark else (br, bc, hb)
        anchor = float(np.percentile(Pv @ nbar, CU.ANCHOR_Q))
        s_par = float((dark - bright) @ nbar)
        rec |= dict(valid=True, s_par=s_par, isd_grey_deg=float(np.degrees(np.arccos(np.clip(nbar @ G3, -1, 1)))))
        for K in (1, 3):
            r_, kind = info["rho_K1"]
            if K == 3:
                gp = g[max(dr - dh, 0):dr + dh + 1, max(dc - dh, 0):dc + dh + 1].ravel()
                gp = gp[gp >= 0]
                if len(gp):
                    r2, k2 = info["rho_K3"][str(int(np.bincount(gp).argmax()))]
                    if np.isfinite(r2):
                        r_, kind = r2, k2
            fin = np.isfinite(r_)
            rec[f"margin_K{K}"] = float(dark @ nbar) + abs(r_) - anchor if fin else float("nan")
            rec[f"match_K{K}"] = abs(s_par - r_) if fin else float("nan")
            rec[f"rho_K{K}"], rec[f"kind_K{K}"] = r_, kind
        out.append(rec)
    return dict(set=setname, stem=stem, pairs=out)


def auc_ci(P, N, n_img):
    if not P or not N:
        return dict(value=float("nan"), ci95=[float("nan")] * 2, n_pos=len(P), n_neg=len(N))
    p, n = np.array(P), np.array(N)
    v = CU.auc(p[:, 1], n[:, 1])
    bs = []
    for row in HA.boot_index(n_img):
        c = np.bincount(row, minlength=n_img)
        wp, wn = c[p[:, 0].astype(int)], c[n[:, 0].astype(int)]
        if wp.sum() and wn.sum():
            bs.append(CU.auc(p[:, 1], n[:, 1], wp, wn))
    return dict(value=v, ci95=HA.ci(bs), n_pos=len(P), n_neg=len(N))


def cmd_q2(a):
    pool(_rho_one, SRC.jobs_42() + SRC.jobs_38(), a.workers)
    T = labels()
    res = pool(_q2_pairs, [(s, st, T[(s, st)]) for s, st in SRC.jobs_42() + SRC.jobs_38()], a.workers)
    groups = {"targets": lambda r: r["type"] == "m" and r["cls"] == "lightness", "controls": lambda r: r["type"] == "i",
              "b": lambda r: r["type"] == "b", "m_chromatic": lambda r: r["type"] == "m" and r["cls"] == "chromatic"}
    S = dict(per_set={}, rho={json.loads((RHO / f"{st}.json").read_text())["stem"]: json.loads((RHO / f"{st}.json").read_text())["rho_K1"]
                               for _, st in SRC.jobs_42() + SRC.jobs_38()})
    for k, R in sets_of(res).items():
        P = {}
        for K in (1, 3):
            e = {}
            for score in ("margin", "match"):
                f = f"{score}_K{K}"
                val = lambda r, f=f: r.get(f, float("nan")) if r.get("valid") else float("nan")
                Pn = [(i, val(r)) for i, X in enumerate(R) for r in X["pairs"] if groups["targets"](r) and np.isfinite(val(r))]
                Nn = [(i, val(r)) for i, X in enumerate(R) for r in X["pairs"] if groups["controls"](r) and np.isfinite(val(r))]
                ns, ps = np.array([x[1] for x in Nn]), np.array([x[1] for x in Pn])
                e[score] = dict(auc=auc_ci(Pn, Nn, len(R)),
                                recall={str(fp): float((ps > np.quantile(ns, 1 - fp)).mean()) if len(ps) and len(ns) else float("nan") for fp in FPRS},
                                ref={g: auc_ci([(i, val(r)) for i, X in enumerate(R) for r in X["pairs"] if sel(r) and np.isfinite(val(r))], Nn, len(R))["value"]
                                     for g, sel in groups.items() if g in ("b", "m_chromatic")})
            vm = lambda r: r.get(f"margin_K{K}", float("nan")) if r.get("valid") else float("nan")
            e["flag_rate"] = {g: (lambda xs: sum(xs) / len(xs) if xs else float("nan"))([vm(r) > 0 for X in R for r in X["pairs"] if sel(r) and np.isfinite(vm(r))])
                              for g, sel in groups.items()}
            e["rho_kinds"] = {kd: sum(1 for X in R for r in X["pairs"] if r.get(f"kind_K{K}") == kd) for kd in ("gmm", "p90", "too_few", "none")}
            P[f"K{K}"] = e
        S["per_set"][k] = P
    (OUT / "q2_pairs.json").write_text(json.dumps([{kk: r[kk] for kk in ("set", "stem", "pairs")} for r in res], default=float))
    txt = json.dumps(S, indent=1, default=float)
    (OUT / "q2.json").write_text(txt)
    L = ["# Phase 8d Q2: shadow depth ρ at pair scale and the corrected bound R3′", "", f"q2.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`.",
         "Targets: lightness-like m; controls: i. AUC [95% image-bootstrap CI]; recall at control FPR 1 / 2 / 5%. Scores: R3′ margin (higher = target) and the "
         "depth match |s∥ − ρ| (higher = target).", ""]
    for k, P in S["per_set"].items():
        L += [f"## The {k}", "", "| K | score | AUC | recall @1 / 2 / 5% | AUC: b vs i, chromatic m vs i |", "|---|---|---|---|---|"]
        for K, e in P.items():
            for sc in ("margin", "match"):
                x = e[sc]
                L.append(f"| {K} | {sc} | {x['auc']['value']:.3f} [{x['auc']['ci95'][0]:.3f}, {x['auc']['ci95'][1]:.3f}] | "
                         + " / ".join(f"{x['recall'][str(f)]:.3f}" for f in FPRS) + f" | {x['ref']['b']:.3f}, {x['ref']['m_chromatic']:.3f} |")
            fr = e["flag_rate"]
            L.append(f"| {K} | R3′ flag rate (margin > 0) | targets {fr['targets']:.3f}, controls {fr['controls']:.3f}, b {fr['b']:.3f}, chromatic m {fr['m_chromatic']:.3f} | "
                     f"ρ source: {e['rho_kinds']} | |")
        L.append("")
    (OUT / "q2.md").write_text("\n".join(L) + "\n")
    print(json.dumps({k: {K: (round(e["margin"]["auc"]["value"], 3), round(e["match"]["auc"]["value"], 3), e["flag_rate"]) for K, e in P.items()} for k, P in S["per_set"].items()}, indent=1, default=float))


# ---------------------------------------------------------------- V1 S1 caches
def cmd_s1(a):
    import phase4c_s1 as P4S
    w = single_thread_workers(a.workers)
    for t in TAU_G:
        out = OUT / f"s1_tg{t:g}"
        out.mkdir(parents=True, exist_ok=True)
        J = dict(out=str(out), workers=w, h_grid=[0.5], min_marker_area=16, tau_g=t, jobs=P4S.jobs(["42", "38"]),
                 result=str(out / "s1_worker_result.json"))
        (out / "s1_jobs.json").write_text(json.dumps(J, indent=1))
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        subprocess.run([str(SRC.CODEBASE / "edges" / ".venv" / "bin" / "python"), str(Path(__file__).resolve().with_name("s1_worker.py")),
                        str(out / "s1_jobs.json")], cwd=SRC.CODEBASE, env=env, check=True)
        R = json.loads((out / "s1_worker_result.json").read_text())
        u = sorted(r["units"]["0.5"] for r in R)
        print(t, dict(n=len(R), probe=sum(r["probe_eq"] for r in R), units_min=u[0], units_median=u[len(u) // 2], units_max=u[-1]))


# ---------------------------------------------------------------- evaluation
def _eval_one(job):
    import dataclasses
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import adapters as AD
    from edge_pipeline import config as CF
    from edge_pipeline import labels as LB
    from edge_pipeline import pipeline as PL
    from edge_pipeline import region_eval as RV
    from edge_pipeline import regions as RE
    from edge_pipeline import regions_v4 as R4
    from edge_pipeline import split_trace as ST
    setname, stem, pairs, traced = job
    cfg = CF.load(V1CFG)
    run = PL.run(cfg, setname, stem)
    ev, _, prov = AD.load(setname, stem)
    prm1 = cfg.policy.regions.builder
    im, mat, occ, sky = PL.region_inputs(setname, stem, ev, run.graph, prm1)
    extra = dict(relaxed=run.out.relaxed, h29=ev.get("mat.edges_h29"), rho=R4.load_rho(stem))
    s1cache = {}

    def s1(t):
        if t not in s1cache:
            p = dataclasses.replace(prm1, s1_tau_g=t)
            units, key = RE.load_s1(stem, p, prov["inputs"])
            base = RE.unit_stats(units, im, prm1)
            s1cache[t] = (units, key, base, RE.unit_core(units, im, prm1), RE.prepare(units, mat, occ, im, prm1, False, None, base))
        return s1cache[t]

    u1, k1, b1_, c1, pr1 = s1(None)
    outs = {"v1": (run.regions, u1, c1, "v1")}
    p3 = dataclasses.replace(prm1, version="3.0", merge_rule="gaec", beta=4.0)
    outs["v3_b4"] = (RE.build(u1, mat, occ, sky, im, p3, False, k1, RE.prepare(u1, mat, occ, im, p3, False, None, b1_)), u1, c1, "v3")
    for nm in variants():
        p = prm_of(prm1, nm)
        units, key, base, core, prep = s1(p.s1_tau_g)
        o = RE.build(units, mat, occ, sky, im, p, False, key, prep, extra=extra if p.merge_rule == "tiered" else None)
        outs[nm] = (o, units, core, "v1")
    ang = LB.angle_classes(setname, stem, pairs)
    P = [dict(p, mcls=ang[p["t"]][1]) for p in pairs]
    recs = {p["t"]: dict(t=p["t"], type=p["type"], w4=p["w4"], cls=p["mcls"], cfg={}, traced=traced.get(p["t"])) for p in P}
    summ = {}
    for name, (o, units, core, mode) in outs.items():
        if o.cannot_added is not None:
            rag = o.rag.copy()
            rag[:, 4] |= o.cannot_added.astype(rag.dtype)
            o_t = dataclasses.replace(o, rag=rag)
        else:
            o_t = o
        cells = RV.pair_cells(o.s2, P)
        tr = ST.Tracer(o_t, units, mat, im, core, prm1, mode)
        fmr = ST.fm_regions(cells)
        eu = {}
        for p in P:
            q = p["q"]
            ar, ac, br, bc = (int(round(float(q[k]))) for k in ("a_row", "a_col", "b_row", "b_col"))
            eu[p["t"]] = (RV.end_label(units, ar, ac, int(q["half_a"])), RV.end_label(units, br, bc, int(q["half_b"])))
        for t, c in cells.items():
            ua, ub = eu[t]
            recs[t]["cfg"][name] = dict(fm=c["fm"], isplit=c["isplit"], s1_level=bool(c["fm"] and ua > 0 and ua == ub))
        for p in P:
            if p["type"] == "i" and cells[p["t"]]["isplit"]:
                recs[p["t"]]["cfg"][name]["tcls"] = tr.classify(p, fmr)[0]
        sm = dict(regions=RV.region_summary(o.s2, prm1.A_min_frac), hash=o.content_hash(), n_units=int(units.max()),
                  area_frac_q=[float(x) for x in np.percentile(np.bincount(o.s2.ravel())[1:] / o.s2.size, [10, 25, 50, 75, 90, 99])])
        if o.v4_info is not None:
            # undone boundaries crossed by annotated pairs (evaluation only)
            crossers = {}
            for p in P:
                ts, pr, pc, _, _ = ST.segment(p["q"], units.shape)
                lab = units[pr, pc]
                for k in np.flatnonzero(lab[1:] != lab[:-1]) + 1:
                    e = (min(int(lab[k - 1]), int(lab[k])), max(int(lab[k - 1]), int(lab[k])))
                    crossers.setdefault(e, set()).add(p["type"])
            und = [dict(why=u_["why"], types=sorted(crossers.get(tuple(u_["e"]), set()))) for rp in o.v4_info["repairs"] for u_ in rp["undone"]]
            sm["v4"] = dict(counts=o.v4_info["counts"], undone=und, rho=o.v4_info["rho"])
        summ[name] = sm
    return dict(set=setname, stem=stem, recs=list(recs.values()), summ=summ)


def cmd_eval(a):
    T = labels()
    tr = json.loads(TRACE.read_text())
    traced = {R["stem"]: {r["t"]: r["cfg"]["v1"]["tcls"] for r in R["recs"] if r["type"] == "i" and r["cfg"]["v1"].get("tcls")} for R in tr}
    res = pool(_eval_one, [(s, st, T[(s, st)], traced.get(st, {})) for s, st in SRC.jobs_42() + SRC.jobs_38()], a.workers)
    names = ["v1", "v3_b4"] + list(variants())
    S = dict(per_set={}, per_image_hash={r["stem"]: {k: v["hash"] for k, v in r["summ"].items()} for r in res})
    for k, R in sets_of(res).items():
        P = {}
        for nm in names:
            n = np.array([r["summ"][nm]["regions"]["n_regions"] for r in R], float)
            e = dict(false_merges=fm_rates(R, nm), classes=class_rates(R, nm), q1=q1_rates(R, nm),
                     regions=dict(n_median=float(np.median(n)), n_q10=float(np.percentile(n, 10)), n_q90=float(np.percentile(n, 90)),
                                  units_median=float(np.median([r["summ"][nm]["n_units"] for r in R])),
                                  area_frac_q_median=[float(np.median([r["summ"][nm]["area_frac_q"][j] for r in R])) for j in range(6)]),
                     restored={c: rate(R, lambda r, c=c: r["type"] == "i" and r.get("traced") == c, lambda r, nm=nm: not r["cfg"][nm]["isplit"]) for c in CLASSES})
            e["restored"]["all"] = rate(R, lambda r: r["type"] == "i" and r.get("traced") is not None, lambda r, nm=nm: not r["cfg"][nm]["isplit"])
            if nm != "v1":
                e["delta_vs_v1"] = {"false_merge": paired(R, lambda r: r["type"] in ("m", "b"), lambda r: r["cfg"]["v1"]["fm"], lambda r, nm=nm: r["cfg"][nm]["fm"]),
                                    "i_split": paired(R, lambda r: r["type"] == "i", lambda r: r["cfg"]["v1"]["isplit"], lambda r, nm=nm: r["cfg"][nm]["isplit"])}
            if "v4" in R[0]["summ"][nm]:
                und = [u for r in R for u in r["summ"][nm]["v4"]["undone"]]
                cnt = {c: int(sum(r["summ"][nm]["v4"]["counts"][c] for r in R)) for c in R[0]["summ"][nm]["v4"]["counts"]}
                by = {}
                for why in ("P2", "P3", "P4", "only"):
                    x = [u for u in und if u["why"] == why]
                    by[why] = dict(n=len(x), correct=sum(1 for u in x if set(u["types"]) & {"m", "b"}), wrong=sum(1 for u in x if "i" in u["types"]))
                e["repairs"] = dict(counts=cnt, undone=len(und), correct_share=(sum(1 for u in und if set(u["types"]) & {"m", "b"}) / len(und)) if und else float("nan"),
                                    wrong_share=(sum(1 for u in und if "i" in u["types"]) / len(und)) if und else float("nan"),
                                    crossed_share=(sum(1 for u in und if u["types"]) / len(und)) if und else float("nan"), by_class=by)
            P[nm] = e
        S["per_set"][k] = P
    (OUT / "eval_records.json").write_text(json.dumps([{kk: r[kk] for kk in ("set", "stem", "recs")} for r in res]))
    txt = json.dumps(S, indent=1, default=float)
    (OUT / "eval.json").write_text(txt)
    (OUT / "eval.md").write_text(render_eval(S, names, hashlib.sha256(txt.encode()).hexdigest()))
    print("ok")


def f3(d):
    return f"{d['value']:.3f} [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]"


def render_eval(S, names, sha):
    L = ["# Phase 8d: region builder v4 variants against v1 and v3 (β 4); descriptive, no selection", "", f"eval.json SHA-256 `{sha}`.",
         "Weighted rates [95% CI]. i splits by Part T class (final state; added cannot-links count as cannot-links). Restored: Phase 8b traced splits whose ends "
         "share a region under the variant.", ""]
    for st, P in S["per_set"].items():
        L += [f"## The {st}", "", "| variant | false merge m+b | m lightness | m chromatic | b | i split | " + " | ".join(CLASSES)
              + " | Δ false merge | Δ i split | regions / image (units) |", "|" + "---|" * (10 + len(CLASSES))]
        for nm in names:
            e = P[nm]
            F, C = e["false_merges"], e["classes"]
            d = e.get("delta_vs_v1")
            L.append(f"| {nm} | {f3(F['false_merge']['w'])} | {F['m_lightness']['w']['value']:.3f} | {F['m_chromatic']['w']['value']:.3f} | {F['b']['w']['value']:.3f} | "
                     f"{f3(C['i_split']['w'])} | " + " | ".join(f"{C[c]['w']['value']:.3f}" for c in CLASSES)
                     + (f" | {f3(d['false_merge']['w'])} | {f3(d['i_split']['w'])}" if d else " | — | —")
                     + f" | {e['regions']['n_median']:.0f} ({e['regions']['units_median']:.0f}) |")
        L += ["", "Restored Phase 8b splits (weighted share of the class restored):", "", "| variant | all | " + " | ".join(CLASSES) + " |", "|" + "---|" * (2 + len(CLASSES))]
        for nm in names:
            r = P[nm]["restored"]
            L.append(f"| {nm} | {r['all']['w']['value']:.3f} | " + " | ".join(f"{r[c]['w']['value']:.3f}" if r[c]['w']['n'] else "—" for c in CLASSES) + " |")
        L += ["", "Q1 per variant (S1-level share of false merges, weighted): all / m lightness / m chromatic / b:", ""]
        for nm in names:
            q = P[nm]["q1"]
            L.append(f"- {nm}: {q['all']['w']['value']:.3f} / {q['m_lightness']['w']['value']:.3f} / {q['m_chromatic']['w']['value']:.3f} / {q['b']['w']['value']:.3f}")
        L += ["", "Repairs (V2, V3): attempted / completed / failed (all protected) / undone; undone decided by P2 / P3 / P4 / only (correct cuts, wrong cuts); "
              "share of undone boundaries crossed by an m or b pair (correct) and by an i pair (wrong):", ""]
        for nm in names:
            r = P[nm].get("repairs")
            if r:
                c = r["counts"]
                L.append(f"- {nm}: {c['repair_attempted']} / {c['repair_completed']} / {c['repair_failed_protected']} / {r['undone']}; "
                         + ", ".join(f"{w} {r['by_class'][w]['n']} ({r['by_class'][w]['correct']}, {r['by_class'][w]['wrong']})" for w in ("P2", "P3", "P4", "only"))
                         + f"; correct {r['correct_share']:.3f}, wrong {r['wrong_share']:.3f}; V3 conversions {c['v3_converted']}; protected skips {c['protected_skips']}")
        L += ["", "Region size (median over images of the per-image area-share quantiles q10 / q25 / q50 / q75 / q90 / q99):", ""]
        for nm in names:
            L.append(f"- {nm}: " + " / ".join(f"{x:.5f}" for x in P[nm]["regions"]["area_frac_q_median"]))
        L.append("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- bundles
ALLOWED_META = {"content_hash", "groups", "region", "provenance", "created"}


def _bundle_one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import bundle_reader as BR
    from edge_pipeline import config as CF
    from edge_pipeline import pipeline as PL
    from edge_pipeline import writer as WR
    from edge_pipeline.provenance import LOCK
    cname, setname, stem, out_dir = job
    cfg = CF.load(CFG_DIR / f"{cname}.yaml")
    run = PL.run(cfg, setname, stem)
    b = WR.bundle_from_run(run, cfg, created=CREATED)
    b.write(out_dir)
    lock = file_sha256(LOCK)
    r = BR.read_bundle(out_dir, stem, expect_env_hash=lock)
    res = dict(config=cname, stem=stem, content_hash=b.content_hash(), reader_ok=r["content_hash"] == b.content_hash(),
               env_hash_is_lock=b.provenance["env"]["env_hash"] == lock, region_hash=b.region["meta"]["content_hash"],
               config_hash=b.provenance["config_hash"], region_in_reader=r["region"] is not None and np.array_equal(r["region"]["s2"], r["group_ids"]))
    arm = next(x for x in ARMS if cname.startswith(x + "_regions_v4"))
    ref = SRC.OUT / "bundles" / f"{arm}_regions_v1"
    with np.load(Path(out_dir) / f"{stem}.npz") as z:
        na = {k: z[k] for k in z.files}
    with np.load(ref / f"{stem}.npz") as z:
        oa = {k: z[k] for k in z.files}
    nonreg = sorted(k for k in oa if k != "group_ids" and not k.startswith("region/"))
    same = all(k in na and na[k].dtype == oa[k].dtype and na[k].shape == oa[k].shape and na[k].tobytes() == oa[k].tobytes() for k in nonreg) and \
        sorted(k for k in na if k != "group_ids" and not k.startswith("region/")) == nonreg
    nm = json.loads((Path(out_dir) / f"{stem}.json").read_text())
    om = json.loads((ref / f"{stem}.json").read_text())
    meta_ok = set(nm) == set(om) and all(nm[k] == om[k] for k in om if k not in ALLOWED_META)
    pn, po = dict(nm["provenance"]), dict(om["provenance"])
    cn, co = pn.pop("components"), po.pop("components")
    for k in ("config_name", "config_hash", "config"):
        pn.pop(k), po.pop(k)
    if pn.get("inputs") != po.get("inputs"):                     # V1: the S1 cache inputs differ by design
        pi, oi = dict(pn.pop("inputs")), dict(po.pop("inputs"))
        inputs_ok = {k: v for k, v in pi.items() if not k.startswith("s1_")} == {k: v for k, v in oi.items() if not k.startswith("s1_")}
    else:
        inputs_ok = True
    prov_ok = inputs_ok and pn == po and {k: v for k, v in cn.items() if k not in ("regions.builder", "s1_worker")} == \
        {k: v for k, v in co.items() if k not in ("regions.builder", "s1_worker")}
    res |= dict(nonregion_identical=bool(same), meta_ok=bool(meta_ok), prov_ok=bool(prov_ok))
    return res


def cmd_bundles(a):
    E = json.loads((OUT / "eval.json").read_text())["per_image_hash"]
    names = cfg_names()
    jobs80 = SRC.jobs_42() + SRC.jobs_38()
    r1 = pool(_bundle_one, [(n, s, t, str(OUT / "bundles" / n)) for n in names for s, t in jobs80], a.workers)
    keys = ("reader_ok", "env_hash_is_lock", "region_in_reader", "nonregion_identical", "meta_ok", "prov_ok")
    S = {}
    for n in names:
        x = [r for r in r1 if r["config"] == n]
        v = n.split("_regions_v4_")[1]
        S[n] = dict(n=len(x), **{k: sum(r[k] for r in x) for k in keys},
                    region_hash_recomputed_equal=sum(r["region_hash"] == E[r["stem"]][v] for r in x), config_hash=sorted({r["config_hash"] for r in x}),
                    sha256_sorted_content_hashes=hashlib.sha256("\n".join(sorted(f"{r['stem']}:{r['content_hash']}" for r in x)).encode()).hexdigest())
    by = {}
    for r in r1:
        by.setdefault((r["config"].split("_regions_v4_")[1], r["stem"]), set()).add(r["region_hash"])
    S["regions_same_across_arms"] = sum(len(v) == 1 for v in by.values())
    S["n_variant_image"] = len(by)
    S["pass"] = all(S[n][k] == 80 for n in names for k in keys + ("region_hash_recomputed_equal",)) and \
        S["regions_same_across_arms"] == len(by) and len({S[n]["config_hash"][0] for n in names}) == len(names)
    (OUT / "bundles.json").write_text(json.dumps(dict(summary=S, run1=r1), indent=1))
    print(json.dumps(dict(pass_=S["pass"], same_across_arms=S["regions_same_across_arms"]), indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("configs", "q1", "q2", "s1", "eval", "bundles"):
        p = sub.add_parser(n)
        p.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    dict(configs=cmd_configs, q1=cmd_q1, q2=cmd_q2, s1=cmd_s1, eval=cmd_eval, bundles=cmd_bundles)[a.cmd](a)


if __name__ == "__main__":
    main()
