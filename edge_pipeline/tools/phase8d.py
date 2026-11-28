#!/usr/bin/env python3
"""Phase 8d (parallel; CPU only; train + val only): Part A diagnostics, region builder v4 (Part B) and R3 re-registered
(Part E). Definitions: METRICS.md "Phase 8d (parallel)".

    edge_pipeline/run_cpu.sh tools/phase8d.py configs                # the 24 v4 configs (8 x 3 arms)
    edge_pipeline/run_cpu.sh tools/phase8d.py diag    [--workers 24] # A1, A2 on regions v1
    edge_pipeline/run_cpu.sh tools/phase8d.py eval    [--workers 24] # B5: v1, v3 (beta 2, 4, 8), v4 (8 configs)
    edge_pipeline/run_cpu.sh tools/phase8d.py bundles [--workers 20] # B6: 24 configs x 80, gated; run 2 deleted after
    edge_pipeline/run_cpu.sh tools/phase8d.py r3      [--workers 24] # Part E
Outputs under outputs/phase8d/.
"""

import argparse
import hashlib
import json
import shutil
import sys
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase8a_regions_v2 import paired, rate  # noqa: E402
from phase8b_regions import CLASSES, class_rates, fm_rates, labels, pool, sets_of  # noqa: E402
from edge_pipeline import cues as CU  # noqa: E402
from edge_pipeline import harness as HA  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import file_sha256  # noqa: E402

OUT = SRC.OUT / "phase8d"
V1CFG = SRC.ROOT / "configs" / "working_default_regions_v1.yaml"
V1B = SRC.OUT / "bundles" / "working_default_regions_v1"
TRACE = SRC.OUT / "phase8b" / "trace" / "records.json"
CFG_DIR = SRC.ROOT / "configs" / "phase8d"
ARMS = ("working_default", "working_default_nolap", "illum_only")
GRID = list(product((0.1, 0.3), (0.1, 0.2), (False, True)))      # w_weak, dpar_max, conflict_split
V3_BETAS = (2.0, 4.0, 8.0)
CREATED = "2026-11-28T00:00:00"
A1_DIST, A1_ANGLE = 6.0, 30.0


def v4name(ww, dp, cs):
    return f"ww{ww:g}_dp{dp:g}_cs{'on' if cs else 'off'}"


def cfg_names():
    return [f"{a}_regions_v4_{v4name(*g)}" for a in ARMS for g in GRID]


def b1_splits():
    T = json.loads(TRACE.read_text())
    return {R["stem"]: [dict(t=r["t"], w4=r["w4"], R1=r["trace"]["R1"], R2=r["trace"]["R2"]) for r in R["recs"]
                        if r["type"] == "i" and r["cfg"]["v1"].get("tcls") == "b1" and r.get("trace")] for R in T}


# ---------------------------------------------------------------- configs
def cmd_configs(a):
    from edge_pipeline import config as CF
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
        src = (SRC.ROOT / "configs" / f"{arm}_regions_v1.yaml").read_text().splitlines()
        k = 0
        while k < len(src) and src[k].startswith("#"):
            k += 1
        for ww, dp, cs in GRID:
            nm = f"{arm}_regions_v4_{v4name(ww, dp, cs)}"
            out = [f"# {nm}: {arm}_regions_v1 with region builder v4 (Phase 8d Part B, parallel): evidence-typed support, two-phase",
                   f"# merge, conflict split {'on' if cs else 'off'}; w_weak {ww:g}, dpar_max {dp:g}. S1, coverage, keep_split as v1. Not adopted."]
            seen = dict(name=0, source=0, version=0, sat=0)
            for ln in src[k:]:
                s = ln.strip()
                ind = ln[:len(ln) - len(ln.lstrip())]
                if s.startswith("name:"):
                    ln, seen["name"] = f"name: {nm}", 1
                elif s.startswith("source: region_builder_v1"):
                    ln, seen["source"] = f"{ind}source: region_builder_v4             # region builder v4 (Phase 8d Part B); a loss input only", 1
                elif s.startswith('version: "1.0"'):
                    ln, seen["version"] = ln.replace('"1.0"', '"4.0"', 1), 1
                out.append(ln)
                if s.startswith("sat_threshold:"):
                    out += [f"{ind}merge_rule: two_phase", f"{ind}w_step: 1.0", f"{ind}w_weak: {ww}", f"{ind}w_none: 1.0",
                            f"{ind}dpar_max: {dp}", f"{ind}conflict_split: {'true' if cs else 'false'}", f"{ind}repair_cap: 200"]
                    seen["sat"] = 1
            if not all(seen.values()):
                raise SystemExit(f"{arm}: template lines missing {seen}")
            (CFG_DIR / f"{nm}.yaml").write_text("\n".join(out) + "\n")
    hs = {}
    for nm in cfg_names():
        cfg = CF.load(CFG_DIR / f"{nm}.yaml")
        cfg.validate()
        b = cfg.policy.regions.builder
        assert (b.merge_rule, b.coverage, b.L_min, b.phi, b.h, b.version) == ("two_phase", "v1", 8, 0.5, 0.5, "4.0")
        hs[nm] = CF.config_hash(cfg)
    assert len(set(hs.values())) == len(hs)
    for nm, h in hs.items():
        print(nm, h)
    print(f"{len(hs)} distinct config hashes")


# ---------------------------------------------------------------- Part A
def endpoints_and_dirs(mat):
    """H29 contour endpoints (8-components ≥ 10 px; a pixel with exactly one 8-neighbour) with their outward direction
    (PCA axis of the component's pixels within 8 px, oriented from their centroid to the endpoint). [(r, c, dr, dc)]."""
    from scipy import ndimage as ndi
    lab, n = ndi.label(mat, structure=np.ones((3, 3), bool))
    size = np.bincount(lab.ravel(), minlength=n + 1)
    nbr = ndi.convolve(mat.astype(np.int32), np.ones((3, 3), np.int32), mode="constant") - 1
    out = []
    for r, c in zip(*np.nonzero(mat & (nbr == 1))):
        k = lab[r, c]
        if size[k] < 10:
            continue
        rr, cc = np.nonzero(lab[max(r - 8, 0):r + 9, max(c - 8, 0):c + 9] == k)
        rr, cc = rr + max(r - 8, 0), cc + max(c - 8, 0)
        sel = (rr - r) ** 2 + (cc - c) ** 2 <= 64
        P = np.c_[rr[sel], cc[sel]].astype(float)
        if len(P) < 3:
            continue
        m = P.mean(0)
        _, _, vt = np.linalg.svd(P - m, full_matrices=False)
        d = vt[0]
        if d @ (np.array([r, c]) - m) < 0:
            d = -d
        out.append((int(r), int(c), float(d[0]), float(d[1])))
    return out


def line_angle_deg(u, v):
    c = abs(float(u @ v)) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-12)
    return float(np.degrees(np.arccos(min(c, 1.0))))


def a1_transferable(B, ends, step_px):
    """B: (k, 2) pixels of the false-merged S1 boundary. True iff some H29 endpoint e lies within 6 px of a step-contour
    pixel s, and some b in B lies within 6 px of s, beyond s along e's outward direction d, with angle(d, b − e) ≤ 30° and
    angle(d, B's local tangent at b) ≤ 30° (PCA of the B pixels within 4 px of b)."""
    if not len(B) or not len(step_px):
        return False
    for r, c, dr, dc in ends:
        e, d = np.array([r, c], float), np.array([dr, dc])
        ds = np.hypot(step_px[:, 0] - r, step_px[:, 1] - c)
        if ds.min() > A1_DIST:
            continue
        s = step_px[int(np.argmin(ds))].astype(float)
        db = np.hypot(B[:, 0] - s[0], B[:, 1] - s[1])
        for b in B[db <= A1_DIST].astype(float):
            if (b - e) @ d <= (s - e) @ d or line_angle_deg(d, b - e) > A1_ANGLE:
                continue
            loc = B[np.hypot(B[:, 0] - b[0], B[:, 1] - b[1]) <= 4].astype(float)
            if len(loc) < 2:
                continue
            _, _, vt = np.linalg.svd(loc - loc.mean(0), full_matrices=False)
            if line_angle_deg(d, vt[0]) <= A1_ANGLE:
                return True
    return False


def _diag_one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import adapters as AD
    from edge_pipeline import bundle_reader as BR
    from edge_pipeline import labels as LB
    from edge_pipeline import region_eval as RV
    from edge_pipeline import regions as RE
    from edge_pipeline import split_trace as ST
    from edge_pipeline.provenance import LOCK
    setname, stem, pairs, b1 = job
    ev, _, _ = AD.load(setname, stem)
    b = BR.read_bundle(V1B, stem, expect_env_hash=file_sha256(LOCK))
    s1, s2 = b["region"]["s1_units"], b["region"]["s2"]
    reg_of = ST.region_of_units(s1, s2)
    mat, raw = ev.get("mat.edges_h29"), ev.get("step.raw")
    lab, ids = CU.contours(raw)
    step_px = np.argwhere(lab > 0)
    ends = endpoints_and_dirs(mat)
    T = RE.gamma_triples(s1)
    W = s1.shape[1]
    ang = LB.angle_classes(setname, stem, pairs)
    recs = []
    for p in pairs:
        if p["type"] not in ("m", "b"):
            continue
        q = p["q"]
        ar, ac, br, bc = (int(round(float(q[k]))) for k in ("a_row", "a_col", "b_row", "b_col"))
        la, lb = RV.end_label(s2, ar, ac, int(q["half_a"])), RV.end_label(s2, br, bc, int(q["half_b"]))
        ua, ub = RV.end_label(s1, ar, ac, int(q["half_a"])), RV.end_label(s1, br, bc, int(q["half_b"]))
        rec = dict(t=p["t"], type=p["type"], w4=p["w4"], cls=ang[p["t"]][1], la=la, lb=lb, ua=ua, ub=ub,
                   fm=bool(la > 0 and la == lb), s1_level=bool(ua > 0 and ua == ub))
        if rec["fm"] and not rec["s1_level"]:
            ts, pr, pc, _, _ = ST.segment(q, s1.shape)
            ul = s1[pr, pc]
            pairs_uv = {(min(int(ul[k - 1]), int(ul[k])), max(int(ul[k - 1]), int(ul[k]))) for k in np.flatnonzero(ul[1:] != ul[:-1]) + 1
                        if reg_of[int(ul[k - 1])] == la and reg_of[int(ul[k])] == la}
            sel = np.zeros(len(T), bool)
            for (u, v) in pairs_uv:
                sel |= (T[:, 0] == u) & (T[:, 1] == v)
            B = np.c_[T[sel, 2] // W, T[sel, 2] % W]
            rec["a1"] = a1_transferable(B, ends, step_px)
            rec["n_boundary_px"] = int(len(B))
        recs.append(rec)
    return dict(set=setname, stem=stem, recs=recs, b1=b1)


def cmd_diag(a):
    T = labels()
    B1 = b1_splits()
    res = pool(_diag_one, [(s, st, T[(s, st)], B1.get(st, [])) for s, st in SRC.jobs_42() + SRC.jobs_38()], a.workers)
    S = {}
    for k, R in sets_of(res).items():
        fmp = lambda r: r["fm"]
        def share(sel):
            n = [(r["w4"], r["s1_level"]) for X in R for r in X["recs"] if sel(r)]
            w = sum(x[0] for x in n)
            return dict(n=len(n), s1_level_w=(sum(x[0] for x in n if x[1]) / w) if w else float("nan"),
                        s1_level_count=(sum(1 for x in n if x[1]) / len(n)) if n else float("nan"))
        # the false merges behind b1 splits: m / b pairs falsely merged inside R1 or R2
        behind, b1rows = [], []
        for X in R:
            by_reg = {}
            for r in X["recs"]:
                if r["fm"]:
                    by_reg.setdefault(r["la"], []).append(r)
            for s_ in X["b1"]:
                defs = by_reg.get(s_["R1"], []) + by_reg.get(s_["R2"], [])
                behind += defs
                b1rows.append(dict(w4=s_["w4"], n_def=len(defs), any_a1=any(d.get("a1", False) for d in defs),
                                   all_s1=bool(defs) and all(d["s1_level"] for d in defs)))
        wb = sum(r["w4"] for r in b1rows)
        S[k] = dict(
            A2=dict(all=share(fmp), m=share(lambda r: r["fm"] and r["type"] == "m"), b=share(lambda r: r["fm"] and r["type"] == "b"),
                    lightness=share(lambda r: r["fm"] and r["cls"] == "lightness"), chromatic=share(lambda r: r["fm"] and r["cls"] == "chromatic"),
                    behind_b1=dict(n=len(behind), s1_level_w=(sum(r["w4"] for r in behind if r["s1_level"]) / max(sum(r["w4"] for r in behind), 1e-12)) if behind else float("nan"),
                                   s1_level_count=(sum(r["s1_level"] for r in behind) / len(behind)) if behind else float("nan"))),
            A1=dict(n_b1=len(b1rows), transferable_w=(sum(r["w4"] for r in b1rows if r["any_a1"]) / wb) if wb else float("nan"),
                    transferable_count=(sum(r["any_a1"] for r in b1rows) / len(b1rows)) if b1rows else float("nan"),
                    no_defining_pair_count=sum(1 for r in b1rows if r["n_def"] == 0),
                    all_defining_s1_level_count=sum(1 for r in b1rows if r["all_s1"]),
                    defining_pairs_tested=sum(1 for d in behind if "a1" in d), defining_pairs_a1=sum(1 for d in behind if d.get("a1"))))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "diag_records.json").write_text(json.dumps([{k: r[k] for k in ("set", "stem", "recs", "b1")} for r in res]))
    txt = json.dumps(S, indent=1, default=float)
    (OUT / "diag.json").write_text(txt)
    L = ["# Phase 8d Part A: diagnostics on regions v1", "", f"diag.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`.", ""]
    for k, D in S.items():
        A1, A2 = D["A1"], D["A2"]
        L += [f"## The {k}", "", f"A1: b1 splits {A1['n_b1']}; transferable (a material contour continued across a step contour into the false-merged boundary): "
              f"weighted {A1['transferable_w']:.3f}, count {A1['transferable_count']:.3f}. Without a defining pair: {A1['no_defining_pair_count']}; all defining "
              f"pairs S1-level: {A1['all_defining_s1_level_count']}; defining pairs tested {A1['defining_pairs_tested']}, passing {A1['defining_pairs_a1']}.", "",
              "A2 (false merges, both ends in one S2 region): share that are S1-level (both ends in one S1 unit), weighted / count:", "",
              "| group | pairs | S1-level (w) | S1-level (count) |", "|---|---|---|---|"]
        for g in ("all", "m", "b", "lightness", "chromatic", "behind_b1"):
            x = A2[g]
            L.append(f"| {g} | {x['n']} | {x['s1_level_w']:.3f} | {x['s1_level_count']:.3f} |")
        L.append("")
    (OUT / "diag.md").write_text("\n".join(L) + "\n")
    print(json.dumps(S, indent=1, default=float)[:3000])


# ---------------------------------------------------------------- Part B evaluation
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
    from edge_pipeline import split_trace as ST
    setname, stem, pairs = job
    cfg = CF.load(V1CFG)
    run = PL.run(cfg, setname, stem)
    ev, _, prov = AD.load(setname, stem)
    prm1 = cfg.policy.regions.builder
    im, mat, occ, sky = PL.region_inputs(setname, stem, ev, run.graph, prm1)
    units, key = RE.load_s1(stem, prm1, prov["inputs"])
    base = RE.unit_stats(units, im, prm1)
    core = RE.unit_core(units, im, prm1)
    extra = dict(relaxed=run.out.relaxed, nodes=run.graph.raster(np.ones(run.graph.n, bool), False, bool), f=RE.load_surface(stem, key))
    outs = {"v1": (run.regions, "v1")}
    for b in V3_BETAS:
        p = dataclasses.replace(prm1, version="3.0", merge_rule="gaec", beta=b)
        outs[f"v3_b{b:g}"] = (RE.build(units, mat, occ, sky, im, p, False, key, RE.prepare(units, mat, occ, im, p, False, None, base)), "v3")
    for ww, dp, cs in GRID:
        p = dataclasses.replace(prm1, version="4.0", merge_rule="two_phase", w_weak=ww, dpar_max=dp, conflict_split=cs)
        outs[v4name(ww, dp, cs)] = (RE.build(units, mat, occ, sky, im, p, False, key, RE.prepare(units, mat, occ, im, p, False, None, base),
                                             extra=extra), "v1")
    ang = LB.angle_classes(setname, stem, pairs)
    P = [dict(p, mcls=ang[p["t"]][1]) for p in pairs]
    ends_u = {}
    for p in P:
        q = p["q"]
        ar, ac, br, bc = (int(round(float(q[k]))) for k in ("a_row", "a_col", "b_row", "b_col"))
        ends_u[p["t"]] = (RV.end_label(units, ar, ac, int(q["half_a"])), RV.end_label(units, br, bc, int(q["half_b"])))
    recs = {p["t"]: dict(t=p["t"], type=p["type"], w4=p["w4"], cls=p["mcls"], cfg={}) for p in P}
    summ = {}
    for name, (o, mode) in outs.items():
        cells = RV.pair_cells(o.s2, P)
        tr = ST.Tracer(o, units, mat, im, core, prm1, mode)               # final-state classes (no log replay)
        fmr = ST.fm_regions(cells)
        for t, c in cells.items():
            ua, ub = ends_u[t]
            recs[t]["cfg"][name] = dict(fm=c["fm"], isplit=c["isplit"], s1_level=bool(c["fm"] and ua > 0 and ua == ub))
        for p in P:
            if p["type"] == "i" and cells[p["t"]]["isplit"]:
                recs[p["t"]]["cfg"][name]["tcls"] = tr.classify(p, fmr)[0]
        sm = dict(regions=RV.region_summary(o.s2, prm1.A_min_frac), hash=o.content_hash())
        if o.v4_info is not None:
            reps = []
            for rp in o.v4_info["repairs"]:
                K, D = set(rp["K_units"]), set(rp["D_units"])
                sep = lambda t: (ends_u[t][0] in K and ends_u[t][1] in D) or (ends_u[t][0] in D and ends_u[t][1] in K)
                inside = lambda t: ends_u[t][0] in K | D and ends_u[t][1] in K | D
                reps.append(dict(S_old=rp["S_old"], S_new=rp["S_new"], n_K=len(K), n_D=len(D),
                                 sep_mb=sum(1 for p in P if p["type"] in ("m", "b") and sep(p["t"])),
                                 sep_i=sum(1 for p in P if p["type"] == "i" and sep(p["t"])),
                                 inside_any=sum(1 for p in P if inside(p["t"]))))
            sm["v4"] = dict(counts=o.v4_info["counts"], repairs=reps, class_px=o.v4_info["class_px"])
        summ[name] = sm
    return dict(set=setname, stem=stem, recs=list(recs.values()), summ=summ)


def s1_rate(R, name, sel):
    return rate(R, lambda r: sel(r) and r["cfg"][name]["fm"], lambda r: r["cfg"][name]["s1_level"])


def cmd_eval(a):
    T = labels()
    res = pool(_eval_one, [(s, st, T[(s, st)]) for s, st in SRC.jobs_42() + SRC.jobs_38()], a.workers)
    names = ["v1"] + [f"v3_b{b:g}" for b in V3_BETAS] + [v4name(*g) for g in GRID]
    S = dict(per_set={}, per_image_hash={r["stem"]: {k: v["hash"] for k, v in r["summ"].items()} for r in res})
    for k, R in sets_of(res).items():
        P = {}
        for nm in names:
            n = np.array([r["summ"][nm]["regions"]["n_regions"] for r in R], float)
            e = dict(false_merges=fm_rates(R, nm), classes=class_rates(R, nm),
                     regions=dict(n_median=float(np.median(n)), n_q10=float(np.percentile(n, 10)), n_q90=float(np.percentile(n, 90))),
                     A2=dict(all=s1_rate(R, nm, lambda r: r["type"] in ("m", "b")), lightness=s1_rate(R, nm, lambda r: r["type"] in ("m", "b") and r["cls"] == "lightness")))
            if nm != "v1":
                e["delta_vs_v1"] = {"false_merge": paired(R, lambda r: r["type"] in ("m", "b"), lambda r: r["cfg"]["v1"]["fm"], lambda r, nm=nm: r["cfg"][nm]["fm"]),
                                    "i_split": paired(R, lambda r: r["type"] == "i", lambda r: r["cfg"]["v1"]["isplit"], lambda r, nm=nm: r["cfg"][nm]["isplit"])}
            if "v4" in R[0]["summ"][nm]:
                reps = [rp for r in R for rp in r["summ"][nm]["v4"]["repairs"]]
                per = [len(r["summ"][nm]["v4"]["repairs"]) for r in R]
                ev_ = [rp for rp in reps if rp["inside_any"] > 0]
                e["repairs"] = dict(total=len(reps), per_image_median=float(np.median(per)), per_image_max=int(max(per)),
                                    at_cap=sum(1 for x in per if x >= 200),
                                    precision=(sum(1 for rp in reps if rp["sep_mb"] > 0) / len(reps)) if reps else float("nan"),
                                    precision_evaluable=(sum(1 for rp in ev_ if rp["sep_mb"] > 0) / len(ev_)) if ev_ else float("nan"),
                                    n_evaluable=len(ev_), separating_i=(sum(1 for rp in reps if rp["sep_i"] > 0) / len(reps)) if reps else float("nan"),
                                    counts={c: int(sum(r["summ"][nm]["v4"]["counts"][c] for r in R)) for c in R[0]["summ"][nm]["v4"]["counts"]})
            P[nm] = e
        S["per_set"][k] = P
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "eval_records.json").write_text(json.dumps([{k: r[k] for k in ("set", "stem", "recs")} for r in res]))
    txt = json.dumps(S, indent=1, default=float)
    (OUT / "eval.json").write_text(txt)
    (OUT / "eval.md").write_text(render_eval(S, names, hashlib.sha256(txt.encode()).hexdigest()))
    print("ok")


def f3(d):
    return f"{d['value']:.3f} [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]"


def render_eval(S, names, sha):
    L = ["# Phase 8d Part B: region builder v4 against v1 and v3 (descriptive; no selection)", "", f"eval.json SHA-256 `{sha}`.",
         "Weighted rates [95% CI]. v4 names: ww = w_weak, dp = δ∥, cs = conflict split. i splits by Part T class (final state).", ""]
    for st, P in S["per_set"].items():
        L += [f"## The {st}", "", "| config | false merge m+b | m lightness | m chromatic | b | i split | " + " | ".join(CLASSES)
              + " | regions / image | A2: S1-level share (all / lightness, w) | Δ false merge | Δ i split |", "|" + "---|" * (11 + len(CLASSES))]
        for nm in names:
            e = P[nm]
            F, C = e["false_merges"], e["classes"]
            d = e.get("delta_vs_v1")
            L.append(f"| {nm} | {f3(F['false_merge']['w'])} | {F['m_lightness']['w']['value']:.3f} | {F['m_chromatic']['w']['value']:.3f} | {F['b']['w']['value']:.3f} | "
                     f"{f3(C['i_split']['w'])} | " + " | ".join(f"{C[c]['w']['value']:.3f}" for c in CLASSES)
                     + f" | {e['regions']['n_median']:.0f} | {e['A2']['all']['w']['value']:.3f} / {e['A2']['lightness']['w']['value']:.3f} | "
                     + (f"{f3(d['false_merge']['w'])} | {f3(d['i_split']['w'])} |" if d else "— | — |"))
        L += ["", "Repairs (conflict split on):", "", "| config | repairs | per image median / max | at cap | precision (separates an m / b pair) | among evaluable (n) | separates an i pair |",
              "|---|---|---|---|---|---|---|"]
        for nm in names:
            r = P[nm].get("repairs")
            if r and r["total"]:
                L.append(f"| {nm} | {r['total']} | {r['per_image_median']:.0f} / {r['per_image_max']} | {r['at_cap']} | {r['precision']:.3f} | "
                         f"{r['precision_evaluable']:.3f} ({r['n_evaluable']}) | {r['separating_i']:.3f} |")
        L.append("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- B6 bundles
ALLOWED_META = {"content_hash", "groups", "region", "provenance", "created"}


def _bundle_one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import bundle_reader as BR
    from edge_pipeline import config as CF
    from edge_pipeline import pipeline as PL
    from edge_pipeline import writer as WR
    from edge_pipeline.provenance import LOCK
    cname, setname, stem, out_dir, check = job
    cfg = CF.load(CFG_DIR / f"{cname}.yaml")
    run = PL.run(cfg, setname, stem)
    b = WR.bundle_from_run(run, cfg, created=CREATED)
    b.write(out_dir)
    lock = file_sha256(LOCK)
    r = BR.read_bundle(out_dir, stem, expect_env_hash=lock)
    res = dict(config=cname, stem=stem, content_hash=b.content_hash(), reader_ok=r["content_hash"] == b.content_hash(),
               env_hash_is_lock=b.provenance["env"]["env_hash"] == lock, region_hash=b.region["meta"]["content_hash"],
               config_hash=b.provenance["config_hash"], region_in_reader=r["region"] is not None and np.array_equal(r["region"]["s2"], r["group_ids"]))
    if check:
        arm = next(x for x in ARMS if cname.startswith(x + "_regions_v4"))
        ref = SRC.OUT / "bundles" / f"{arm}_regions_v1"
        with np.load(Path(out_dir) / f"{stem}.npz") as z:
            na = {k: z[k] for k in z.files}
        with np.load(ref / f"{stem}.npz") as z:
            oa = {k: z[k] for k in z.files}
        nonreg = sorted(k for k in oa if k != "group_ids" and not k.startswith("region/"))
        same = set(na) == set(oa) and all(na[k].dtype == oa[k].dtype and na[k].shape == oa[k].shape and na[k].tobytes() == oa[k].tobytes() for k in nonreg)
        nm = json.loads((Path(out_dir) / f"{stem}.json").read_text())
        om = json.loads((ref / f"{stem}.json").read_text())
        meta_ok = set(nm) == set(om) and all(nm[k] == om[k] for k in om if k not in ALLOWED_META)
        pn, po = dict(nm["provenance"]), dict(om["provenance"])
        cn, co = pn.pop("components"), po.pop("components")
        for k in ("config_name", "config_hash", "config"):
            pn.pop(k), po.pop(k)
        prov_ok = pn == po and {k: v for k, v in cn.items() if k != "regions.builder"} == {k: v for k, v in co.items() if k != "regions.builder"}
        res |= dict(nonregion_identical=bool(same), s1_identical=na["region/s1_units"].tobytes() == oa["region/s1_units"].tobytes(),
                    meta_ok=bool(meta_ok), prov_ok=bool(prov_ok))
    return res


def cmd_bundles(a):
    E = json.loads((OUT / "eval.json").read_text())["per_image_hash"]
    names = cfg_names()
    jobs80 = SRC.jobs_42() + SRC.jobs_38()
    r1 = pool(_bundle_one, [(n, s, t, str(OUT / "bundles" / n), True) for n in names for s, t in jobs80], a.workers)
    r2 = pool(_bundle_one, [(n, s, t, str(OUT / "bundles_run2" / n), False) for n in names for s, t in jobs80], a.workers)
    h2 = {(r["config"], r["stem"]): r["content_hash"] for r in r2}
    keys = ("reader_ok", "env_hash_is_lock", "region_in_reader", "nonregion_identical", "s1_identical", "meta_ok", "prov_ok")
    S = {}
    for n in names:
        x = [r for r in r1 if r["config"] == n]
        v = n.split("_regions_v4_")[1]
        S[n] = dict(n=len(x), **{k: sum(r[k] for r in x) for k in keys}, determinism=sum(r["content_hash"] == h2[(n, r["stem"])] for r in x),
                    region_hash_equals_eval=sum(r["region_hash"] == E[r["stem"]][v] for r in x), config_hash=sorted({r["config_hash"] for r in x}),
                    sha256_sorted_content_hashes=hashlib.sha256("\n".join(sorted(f"{r['stem']}:{r['content_hash']}" for r in x)).encode()).hexdigest())
    by = {}
    for r in r1:
        by.setdefault((r["config"].split("_regions_v4_")[1], r["stem"]), set()).add(r["region_hash"])
    S["regions_same_across_arms"] = sum(len(v) == 1 for v in by.values())
    S["n_config_image"] = len(by)
    S["pass"] = all(S[n][k] == 80 for n in names for k in keys + ("determinism", "region_hash_equals_eval")) and \
        S["regions_same_across_arms"] == len(by) and len({S[n]["config_hash"][0] for n in names}) == len(names)
    (OUT / "bundles.json").write_text(json.dumps(dict(summary=S, run1=r1, run2=r2), indent=1))
    if S["pass"]:
        shutil.rmtree(OUT / "bundles_run2")                      # B6: delete the second run once determinism is recorded
    print(json.dumps(dict(pass_=S["pass"], same_across_arms=S["regions_same_across_arms"], run2_deleted=S["pass"]), indent=1))


# ---------------------------------------------------------------- Part E
KS_E = (1, 3)
MARGINS = (0.0, 0.1)
FPRS_E = (0.01, 0.02, 0.05)
G3 = np.ones(3) / np.sqrt(3)
ANGLE_BINS = (("<5", 0, 5), ("5-10", 5, 10), (">10", 10, 1e9))


def _r3_one(job):
    import cv2
    cv2.setNumThreads(1)
    SRC.ie_path()
    import annotate_pairs as AP
    import common as C
    import importance as IM
    from edge_pipeline import adapters as AD
    from edge_pipeline import bundle_reader as BR
    from edge_pipeline import labels as LB
    from edge_pipeline.provenance import LOCK
    setname, stem, pairs = job
    ev, _, _ = AD.load(setname, stem)
    img = C.load_rgb(AD.image_inputs(setname, stem)["image"])
    p, valid = C.log_rgb(img), C.valid_mask(img)
    isd = BR.read_bundle(V1B, stem, expect_env_hash=file_sha256(LOCK))["isd"].astype(np.float64)
    L4 = IM.smooth(IM.lum(img), 4.0)
    lab, ids = CU.contours(ev.get("step.raw"))
    rr, cc = CU.sample_points(lab, ids)
    steps = [x for x in CU.point_steps(rr, cc, p, isd, valid, L4) if x is not None and x[0] < 0]
    xs = np.array([x[0] for x in steps])
    rho = {}
    for K in KS_E:
        img_rho = CU.gmm2_deeper(xs)
        rho[K] = {-1: img_rho}
        if K > 1:
            g = CU.normal_groups(ev.get("geom.n_hat"), ev.get("geom.normal_valid"), K, valid.shape)
            gs = np.array([g[x[1]] for x in steps]) if steps else np.zeros(0, int)
            for k in range(K):
                v = xs[gs == k]
                rho[K][k] = CU.gmm2_deeper(v) if len(v) >= CU.GMM_MIN_N else (float("nan"), "too_few")
            rho[K]["groups"] = g
    Pv = p[valid].astype(np.float64)
    bad = np.zeros(valid.shape, bool)
    ang = LB.angle_classes(setname, stem, pairs)
    out = []
    for pr in pairs:
        q = pr["q"]
        ar, ac, br, bc = (int(round(float(q[k]))) for k in ("a_row", "a_col", "b_row", "b_col"))
        ha, hb = int(q["half_a"]), int(q["half_b"])
        ma, _, _ = AP.patch_stats(p, valid, bad, ar, ac, ha)
        mb, _, _ = AP.patch_stats(p, valid, bad, br, bc, hb)
        na, _, _ = AP.patch_stats(isd, valid, bad, ar, ac, ha)
        nb, _, _ = AP.patch_stats(isd, valid, bad, br, bc, hb)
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
        dv = float(dark @ nbar)
        rec |= dict(valid=True, s_par=float((dark - bright) @ nbar), isd_grey_deg=float(np.degrees(np.arccos(np.clip(nbar @ G3, -1, 1)))))
        for K in KS_E:
            r_, kind = rho[K][-1]
            if K > 1:
                gp = rho[K]["groups"][max(dr - dh, 0):dr + dh + 1, max(dc - dh, 0):dc + dh + 1].ravel()
                gp = gp[gp >= 0]
                if len(gp):
                    r2, k2 = rho[K].get(int(np.bincount(gp).argmax()), (float("nan"), "too_few"))
                    if np.isfinite(r2):
                        r_, kind = r2, k2
            rec[f"rho_K{K}"], rec[f"rho_kind_K{K}"] = r_, kind
            rec[f"margin_K{K}"] = dv + abs(r_) - anchor if np.isfinite(r_) else float("nan")
        out.append(rec)
    info = dict(n_points=int(len(rr)), n_darkening=int(len(xs)), rho={str(K): {str(k): v for k, v in rho[K].items() if k != "groups"} for K in KS_E})
    d = OUT / "r3_features"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{stem}.json").write_text(json.dumps(dict(set=setname, stem=stem, image=info, pairs=out), default=float))
    return dict(set=setname, stem=stem, info=info, pairs=out)


def cmd_r3(a):
    T = labels()
    res = pool(_r3_one, [(s, st, T[(s, st)]) for s, st in SRC.jobs_42() + SRC.jobs_38()], a.workers)
    tgt = lambda r: r["type"] == "m" and r["cls"] == "lightness"
    ctl = lambda r: r["type"] == "i"
    groups = {"targets": tgt, "controls": ctl, "b": lambda r: r["type"] == "b", "m_chromatic": lambda r: r["type"] == "m" and r["cls"] == "chromatic"}
    S = dict(per_set={}, images={r["stem"]: r["info"] for r in res})
    for k, R in sets_of(res).items():
        P = {}
        for K in KS_E:
            f = f"margin_K{K}"
            def val(r):
                return r.get(f, float("nan")) if r.get("valid") else float("nan")

            def block(extra=lambda r: True):
                b = {}
                for m in MARGINS:
                    b[f"flag_m{m:g}"] = {g: (lambda xs: (sum(xs) / len(xs)) if xs else float("nan"))(
                        [val(r) > m for X in R for r in X["pairs"] if sel(r) and extra(r) and np.isfinite(val(r))]) for g, sel in groups.items()}
                Pn = [(i, val(r), r["w4"]) for i, X in enumerate(R) for r in X["pairs"] if tgt(r) and extra(r) and np.isfinite(val(r))]
                Nn = [(i, val(r), r["w4"]) for i, X in enumerate(R) for r in X["pairs"] if ctl(r) and extra(r) and np.isfinite(val(r))]
                b["auc"] = _auc_ci(Pn, Nn, len(R))
                ns = np.array([x[1] for x in Nn])
                ps = np.array([x[1] for x in Pn])
                b["recall"] = {str(fp): (float((ps > np.quantile(ns, 1 - fp)).mean()) if len(ps) and len(ns) else float("nan")) for fp in FPRS_E}
                b["coverage"] = dict(targets=len(Pn), controls=len(Nn))
                return b
            e = block()
            e["by_angle"] = {nm: block(lambda r, lo=lo, hi=hi: bool(r.get("valid")) and lo <= r["isd_grey_deg"] < hi) for nm, lo, hi in ANGLE_BINS}
            # accuracy (reading of the truncated item): rho-hat against the annotated shadows' along-n steps (i pairs)
            err = np.array([r["s_par"] - r[f"rho_K{K}"] for X in R for r in X["pairs"] if ctl(r) and r.get("valid") and np.isfinite(r.get(f"rho_K{K}", np.nan))])
            e["accuracy_vs_i"] = dict(n=int(len(err)), median_signed=float(np.median(err)) if len(err) else float("nan"),
                                      median_abs=float(np.median(np.abs(err))) if len(err) else float("nan"),
                                      within_0_25=float((np.abs(err) <= 0.25).mean()) if len(err) else float("nan"),
                                      within_0_5=float((np.abs(err) <= 0.5).mean()) if len(err) else float("nan"))
            e["rho_kinds"] = {kd: sum(1 for X in R for r in X["pairs"] if r.get(f"rho_kind_K{K}") == kd) for kd in ("gmm", "single", "too_few", "none")}
            P[f"K{K}"] = e
        S["per_set"][k] = P
    txt = json.dumps(S, indent=1, default=float)
    (OUT / "r3.json").write_text(txt)
    (OUT / "r3.md").write_text(render_r3(S, hashlib.sha256(txt.encode()).hexdigest()))
    print(json.dumps({k: {K: (round(v["auc"]["value"], 3), v["flag_m0"]["targets"], v["flag_m0"]["controls"]) for K, v in P.items()} for k, P in S["per_set"].items()}, indent=1))


def _auc_ci(Pn, Nn, n_img):
    if not Pn or not Nn:
        return dict(value=float("nan"), ci95=[float("nan")] * 2)
    p, n = np.array(Pn), np.array(Nn)
    v = CU.auc(p[:, 1], n[:, 1])
    bs = []
    for row in HA.boot_index(n_img):
        c = np.bincount(row, minlength=n_img)
        wp, wn = c[p[:, 0].astype(int)], c[n[:, 0].astype(int)]
        if wp.sum() and wn.sum():
            bs.append(CU.auc(p[:, 1], n[:, 1], wp, wn))
    return dict(value=v, ci95=HA.ci(bs))


def render_r3(S, sha):
    L = ["# Phase 8d Part E: R3 re-registered (ρ̂ at pair scale; brightness bound)", "", f"r3.json SHA-256 `{sha}`.",
         "Flag = dark side · n̄ + |ρ̂| > anchor + m. AUC of the continuous margin (targets = lightness-like m vs controls = i) [95% image-bootstrap CI]; "
         "recall at control FPR 1 / 2 / 5% on the margin.", ""]
    for st, P in S["per_set"].items():
        L += [f"## The {st}", "", "| K | flag m 0: targets / controls / b / chromatic m | flag m 0.1: targets / controls / b / chromatic m | AUC | recall @1 / 2 / 5% | "
              "accuracy vs i: median signed / abs error, within 0.25 / 0.5 | ρ̂ source (pairs: gmm / single / group too few) |", "|---|---|---|---|---|---|---|"]
        for K, e in P.items():
            fl = lambda m: " / ".join(f"{e[f'flag_m{m}'][g]:.3f}" for g in ("targets", "controls", "b", "m_chromatic"))
            a = e["accuracy_vs_i"]
            L.append(f"| {K} | {fl('0')} | {fl('0.1')} | {f3(e['auc'])} | " + " / ".join(f"{e['recall'][str(x)]:.3f}" for x in FPRS_E)
                     + f" | {a['median_signed']:.2f} / {a['median_abs']:.2f}, {a['within_0_25']:.2f} / {a['within_0_5']:.2f} | "
                     f"{e['rho_kinds']['gmm']} / {e['rho_kinds']['single']} / {e['rho_kinds']['too_few']} |")
        L += ["", "By per-pair ISD angle from grey (AUC [CI]; flag m 0 targets / controls; recall @5%):", "", "| K | <5° | 5–10° | >10° |", "|---|---|---|---|"]
        for K, e in P.items():
            cell = lambda x: f"{f3(x['auc'])}; {x['flag_m0']['targets']:.3f} / {x['flag_m0']['controls']:.3f}; {x['recall']['0.05']:.3f}"
            L.append(f"| {K} | " + " | ".join(cell(e["by_angle"][b]) for b, _, _ in ANGLE_BINS) + " |")
        L.append("")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("configs", "diag", "eval", "bundles", "r3"):
        p = sub.add_parser(n)
        p.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    dict(configs=cmd_configs, diag=cmd_diag, eval=cmd_eval, bundles=cmd_bundles, r3=cmd_r3)[a.cmd](a)


if __name__ == "__main__":
    main()
