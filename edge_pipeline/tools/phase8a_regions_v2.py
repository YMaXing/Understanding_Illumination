#!/usr/bin/env python3
"""Phase 8a Part A (parallel; CPU only; train + val only): region builder v2 (junction-aware coverage). Nothing is selected
or adopted here; the loss-level selection comes after Phase 7d. Definitions: METRICS.md "Phase 8a (parallel)".

    edge_pipeline/run_cpu.sh tools/phase8a_regions_v2.py eval    [--workers 24]   # the 42 and the 38, v1 + 6 v2 configs
    edge_pipeline/run_cpu.sh tools/phase8a_regions_v2.py bundles [--workers 24]   # 18 configs x 80 bundles, gated

eval, per image: pipeline.run(working_default_regions_v1) gives the pass-1 graph (final p_mat; identical across the three
arms) and the v1 regions (checked against the v1 bundle's region content hash). The six v2 configs (theta_tol {20, 30, 45}
× L_min {8, 16}, phi 0.5, h 0.5) are built on the same S1 units with mat.fine_theta. For v1 and each v2 config, the v1.1
i / b / m pairs (outputs/phase4b/labels.json) are mapped to regions (region_eval: patch majority) and scored:
  false merges (m + b; m, b; m and b by Study 1 class: lightness-like / chromatic / unclassified), i splits with their
  cause (a)-(d) (the Phase 5 registration, copied from tools/phase5_sizing.py), coverage (an end's centre in the band,
  small, sky mask, or any); regions per image, area quantiles, keep_split counts, merge-log counts, and the label-free
  coverage counts (Γ pixels covered under the v1 rule and under v2).
Rates: |s(4)|-weighted (primary) and unweighted ratio-of-sums, 95% image-bootstrap CIs (harness.boot_index), the 42 and
the 38 separately; paired Δ (v2 − v1) alongside, descriptive only.
Writes outputs/phase8a/regions_v2/{records.json, eval.json, eval.md}.

bundles: for each of the 18 configs (configs/phase8a/) and the 80 images, pipeline.run -> writer.bundle_from_run ->
outputs/phase8a/bundles/<config>/, read back with bundle_reader (expect_env_hash = env.lock). Gate:
  - round trip: the reader's content hash equals the writer's;
  - determinism: a second, independent process pool writes outputs/phase8a/bundles_run2/<config>/ with identical content
    hashes;
  - every non-region array (all npz keys except group_ids and region/*) byte-identical (dtype, shape, bytes) to the same
    arm's v1 bundle (outputs/bundles/<arm>_regions_v1/), region/s1_units identical too, and every meta field equal except
    content_hash, groups, region and provenance (config name, hash, payload and the regions.builder component);
  - the region content hash equals eval's for the same (config, image), and is the same across the three arms.
Writes outputs/phase8a/bundles.json.
"""

import argparse
import hashlib
import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase8a_configs as P8C  # noqa: E402
from edge_pipeline import harness as HA  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import file_sha256  # noqa: E402

OUT = SRC.OUT / "phase8a"
OUT_A = OUT / "regions_v2"
LABELS = SRC.OUT / "phase4b" / "labels.json"
V1CFG = SRC.ROOT / "configs" / "working_default_regions_v1.yaml"
V1_BUNDLES = SRC.OUT / "bundles"
CREATED = "2026-11-28T00:00:00"
V2 = [(t, L) for t in P8C.TOLS for L in P8C.LMINS]
CFGS = ["v1"] + [f"t{t}_L{L}" for t, L in V2]
MASKS = ("band", "small", "sky", "any")


def single_thread_workers(workers: int) -> int:
    cap = int(os.environ.get("CPU_CAP", max(os.cpu_count() - 4, 1)))
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"                                      # inherited by the spawned workers
    return max(1, min(workers, cap))


# ---------------------------------------------------------------- eval
def _eval_one(job):
    import dataclasses
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import adapters as AD
    from edge_pipeline import config as CF
    from edge_pipeline import labels as LB
    from edge_pipeline import pipeline as PL
    from edge_pipeline import policy as PO
    from edge_pipeline import region_eval as RV
    from edge_pipeline import regions as RE
    setname, stem, pairs = job
    cfg = CF.load(V1CFG)
    run = PL.run(cfg, setname, stem)
    ev, _, prov = AD.load(setname, stem)
    prm1 = cfg.policy.regions.builder
    im, mat, occ, sky = PL.region_inputs(setname, stem, ev, run.graph, prm1)
    units, key = RE.load_s1(stem, prm1, prov["inputs"])
    theta = ev.get("mat.fine_theta")
    base = RE.unit_stats(units, im, prm1)
    core = RE.unit_core(units, im, prm1)
    d_mat = PO.dist_to(mat)
    v1_bundle = json.loads((V1_BUNDLES / "working_default_regions_v1" / f"{stem}.json").read_text())["region"]["content_hash"]
    outs = {"v1": run.regions}
    for (t, L) in V2:
        p = dataclasses.replace(prm1, version="2.0", coverage="junction_v2", theta_tol_deg=float(t), L_min=L)
        outs[f"t{t}_L{L}"] = RE.build(units, mat, occ, sky, im, p, False, key, RE.prepare(units, mat, occ, im, p, False, theta, base))
    ang = LB.angle_classes(setname, stem, pairs)
    P = [dict(p, mcls=ang[p["t"]][1] if p["type"] in ("m", "b") else "") for p in pairs]
    H, W = units.shape
    recs = {p["t"]: dict(t=p["t"], type=p["type"], w4=p["w4"], cls=p["mcls"], cfg={}) for p in P}
    summ = {}
    for name, o in outs.items():
        masks = dict(o.masks)
        masks["any"] = masks["band"] | masks["small"] | masks["sky"]
        cells = RV.pair_cells(o.s2, P, {k: masks[k] for k in MASKS})
        causes = isplit_causes(o, units, core, im, d_mat, P, cells, prm1)   # r_b, veto, D_mu params: equal in v1 and v2
        for t, c in cells.items():
            recs[t]["cfg"][name] = dict(fm=c["fm"], isplit=c["isplit"], cause=causes.get(t), **{f"m_{k}": c[f"masked_{k}"] for k in MASKS})
        st = {k: v for k, v in o.stats.items() if k != "region_area"}
        summ[name] = dict(regions=RV.region_summary(o.s2, prm1.A_min_frac), stats=st, hash=o.content_hash())
    return dict(set=setname, stem=stem, recs=list(recs.values()), summ=summ, v1_hash_equal=outs["v1"].content_hash() == v1_bundle,
                n_units=int(units.max()))


def isplit_causes(o, s1, core, im, d_mat, pairs, cells, prm):
    """Phase 5 i-split causes (METRICS.md "Phase 5 additions"; the crossing logic of tools/phase5_sizing.py, copied):
    per split i pair, the highest-priority cause over the S2 label changes along its A–B segment."""
    from edge_pipeline import regions as RE
    s2 = o.s2
    H, W = s2.shape
    keep = {(int(u), int(v)): bool(k) for u, v, _, _, k in o.rag}
    first = {}
    flat1, flat2 = s1.ravel(), s2.ravel()
    _, ix = np.unique(flat1, return_index=True)
    for u_, i_ in zip(np.unique(flat1), ix):
        first[int(u_)] = int(flat2[i_])
    reg_cl = {(min(first[u], first[v]), max(first[u], first[v])) for (u, v), k in keep.items() if k and first[u] != first[v]}
    reg_units = {}
    for u, r in first.items():
        reg_units.setdefault(r, []).append(u)
    cache = {}

    def reg_stats(r):
        if r not in cache:
            cache[r] = RE.stats_of(im, np.concatenate([core[u] for u in reg_units[r]]))
        return cache[r]

    out = {}
    for p in pairs:
        c = cells[p["t"]]
        if p["type"] != "i" or not c["isplit"]:
            continue
        q = p["q"]
        ar_, ac_, br_, bc_ = (int(round(float(q[k]))) for k in ("a_row", "a_col", "b_row", "b_col"))
        L_ = float(np.hypot(br_ - ar_, bc_ - ac_))
        ts = np.arange(0, L_ + 1e-9, 0.5)
        u = np.array([br_ - ar_, bc_ - ac_]) / max(L_, 1e-9)
        pr = np.clip(np.round(ar_ + ts * u[0]).astype(int), 0, H - 1)
        pc = np.clip(np.round(ac_ + ts * u[1]).astype(int), 0, W - 1)
        lab2 = s2[pr, pc]
        best = "d"
        for k in np.flatnonzero(lab2[1:] != lab2[:-1]) + 1:
            uu, vv = int(s1[pr[k - 1], pc[k - 1]]), int(s1[pr[k], pc[k]])
            e = (min(uu, vv), max(uu, vv))
            R1, R2 = int(lab2[k - 1]), int(lab2[k])
            ks = keep.get(e, False)
            near_mat = d_mat[pr[k], pc[k]] <= prm.r_b + 1
            on_edge = abs(ts[k] - p["edge_pos"]) <= 2 + prm.r_b
            if ks and near_mat and on_edge:
                cause = "a"
            elif ks or (min(R1, R2), max(R1, R2)) in reg_cl:
                cause = "b"
            elif not (RE.region_distance(reg_stats(min(R1, R2)), reg_stats(max(R1, R2)), prm) <= prm.veto_threshold):
                cause = "c"
            else:
                cause = "d"
            best = min(best, cause)
        out[p["t"]] = best
    return out


def rate(res, den, num):
    """{w, u: {value, ci95, n}}: Σ num / Σ den per image, ratio of sums, image bootstrap (harness.boot_index)."""
    A = {"w": np.zeros((len(res), 2)), "u": np.zeros((len(res), 2))}
    for i, R in enumerate(res):
        for r in R["recs"]:
            if den(r):
                x = 1.0 if num(r) else 0.0
                A["w"][i] += (r["w4"] * x, r["w4"])
                A["u"][i] += (x, 1.0)
    idx = HA.boot_index(len(res))
    return {k: dict(value=HA._ratio(A[k]), ci95=HA.ci(HA._ratio(A[k], idx)) if A[k][:, 1].sum() else [float("nan")] * 2,
                    n=int(A["u"][:, 1].sum())) for k in ("w", "u")}


def paired(res, den, num_a, num_b):
    """Δ = rate(b) − rate(a) on the same pairs, paired bootstrap."""
    A = {k: np.zeros((len(res), 3)) for k in ("w", "u")}
    for i, R in enumerate(res):
        for r in R["recs"]:
            if den(r):
                for k, wt in (("w", r["w4"]), ("u", 1.0)):
                    A[k][i] += (wt * num_a(r), wt * num_b(r), wt)
    idx = HA.boot_index(len(res))
    out = {}
    for k in ("w", "u"):
        X = A[k][idx].sum(1)
        d = (X[:, 1] - X[:, 0]) / np.maximum(X[:, 2], 1e-12)
        tot = A[k].sum(0)
        out[k] = dict(value=float((tot[1] - tot[0]) / tot[2]) if tot[2] else float("nan"), ci95=HA.ci(d))
    return out


FORMS = {
    "false_merge": (lambda r: r["type"] in ("m", "b"), "fm"),
    "false_merge_m": (lambda r: r["type"] == "m", "fm"),
    "false_merge_b": (lambda r: r["type"] == "b", "fm"),
    "false_merge_m_lightness": (lambda r: r["type"] == "m" and r["cls"] == "lightness", "fm"),
    "false_merge_m_chromatic": (lambda r: r["type"] == "m" and r["cls"] == "chromatic", "fm"),
    "false_merge_m_unclassified": (lambda r: r["type"] == "m" and r["cls"] == "nan", "fm"),
    "false_merge_b_lightness": (lambda r: r["type"] == "b" and r["cls"] == "lightness", "fm"),
    "false_merge_b_chromatic": (lambda r: r["type"] == "b" and r["cls"] == "chromatic", "fm"),
    "i_split": (lambda r: r["type"] == "i", "isplit"),
    **{f"coverage_{k}": (lambda r: True, f"m_{k}") for k in MASKS},
}


def summarize(res):
    S = {}
    for name in CFGS:
        f = {nm: rate(res, den, lambda r, key=key, name=name: r["cfg"][name][key]) for nm, (den, key) in FORMS.items()}
        for c in "abcd":
            f[f"i_split_cause_{c}"] = rate(res, lambda r: r["type"] == "i", lambda r, c=c, name=name: r["cfg"][name]["isplit"] and r["cfg"][name]["cause"] == c)
        if name != "v1":
            f["delta_vs_v1"] = {nm: paired(res, FORMS[nm][0], lambda r, key=FORMS[nm][1]: r["cfg"]["v1"][key],
                                           lambda r, key=FORMS[nm][1], name=name: r["cfg"][name][key])
                                for nm in ("false_merge", "false_merge_m_lightness", "false_merge_m_chromatic", "false_merge_b", "i_split")}
            f["delta_vs_v1"]["i_split_cause_b"] = paired(res, lambda r: r["type"] == "i",
                                                         lambda r: r["cfg"]["v1"]["isplit"] and r["cfg"]["v1"]["cause"] == "b",
                                                         lambda r, name=name: r["cfg"][name]["isplit"] and r["cfg"][name]["cause"] == "b")
        g = [r["summ"][name] for r in res]
        n = np.array([x["regions"]["n_regions"] for x in g], float)
        st = {k: int(sum(x["stats"][k] for x in g)) for k in ("n_units", "n_regions", "n_rag_edges", "n_keep_split", "n_merge",
                                                                "n_cannot_link", "n_appearance_veto")}
        if name != "v1":
            cov = {k: int(sum(x["stats"]["coverage"][k] for x in g)) for k in g[0]["stats"]["coverage"]}
            st["coverage_px"] = cov
            st["covered_share_of_v1_rule"] = cov["n_covered_v2"] / max(cov["n_covered_v1_rule"], 1)
        f["regions"] = dict(n_median=float(np.median(n)), n_q10=float(np.percentile(n, 10)), n_q90=float(np.percentile(n, 90)),
                            n_min=float(n.min()), n_max=float(n.max()),
                            largest_share_median=float(np.median([x["regions"]["area_frac_max"] for x in g])),
                            area_median_median=float(np.median([x["regions"]["area_frac_median"] for x in g])),
                            small_area_share_mean=float(np.mean([x["regions"]["small_area_frac"] for x in g])), **st)
        S[name] = f
    return S


def cmd_eval(a):
    L = json.loads(LABELS.read_text())
    if not L["summary"]["pass"]:
        raise SystemExit("labels.json gate failed")
    T = {(r["set"], r["stem"]): r["v11"] for r in L["images"]}
    jobs = [(s, st, T[(s, st)]) for s, st in SRC.jobs_42() + SRC.jobs_38()]
    w = single_thread_workers(a.workers)
    with ProcessPoolExecutor(w, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_eval_one, jobs))
    sets = {"42": [r for r in res if r["set"] != SRC.FRESH_SET], "38": [r for r in res if r["set"] == SRC.FRESH_SET]}
    S = dict(n_images={k: len(v) for k, v in sets.items()}, v1_hash_equal=sum(r["v1_hash_equal"] for r in res),
             per_set={k: summarize(v) for k, v in sets.items()},
             per_image_hash={r["stem"]: {k: v["hash"] for k, v in r["summ"].items()} for r in res})
    OUT_A.mkdir(parents=True, exist_ok=True)
    (OUT_A / "records.json").write_text(json.dumps([{k: r[k] for k in ("set", "stem", "recs")} for r in res]))
    txt = json.dumps(S, indent=1, default=float)
    (OUT_A / "eval.json").write_text(txt)
    (OUT_A / "eval.md").write_text(render(S, hashlib.sha256(txt.encode()).hexdigest()))
    print(json.dumps(dict(v1_hash_equal=S["v1_hash_equal"], n=len(res)), indent=1))


def f3(d):
    return f"{d['value']:.3f} [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]"


def render(S, sha):
    L = ["# Phase 8a Part A: region builder v2 (junction-aware coverage), descriptive; no selection", "",
         f"eval.json SHA-256 `{sha}`. v1 rebuilt here equals the v1 bundles' region hash on {S['v1_hash_equal']} / 80 images.",
         "Weighted (|s(4)|) rates with 95% image-bootstrap CIs; unweighted in brackets. v2 configs: t = theta_tol (deg), L = L_min; "
         "phi 0.5, h 0.5. v1 = regions v1 (h 0.5, L_min 8, phi 0.5).", ""]
    for st, P in S["per_set"].items():
        L += [f"## The {st}", "", "| config | false merge m+b | m lightness-like | m chromatic | b | i split | (a) | (b) | (c) | (d) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for c in CFGS:
            f = P[c]
            L.append(f"| {c} | {f3(f['false_merge']['w'])} ({f['false_merge']['u']['value']:.3f}) | {f3(f['false_merge_m_lightness']['w'])} | "
                     f"{f3(f['false_merge_m_chromatic']['w'])} | {f3(f['false_merge_b']['w'])} | {f3(f['i_split']['w'])} ({f['i_split']['u']['value']:.3f}) | "
                     + " | ".join(f"{f[f'i_split_cause_{x}']['w']['value']:.3f}" for x in "abcd") + " |")
        L += ["", "Paired Δ (v2 − v1), weighted, 95% CI:", "", "| config | Δ false merge | Δ m lightness | Δ m chromatic | Δ b | Δ i split | Δ cause (b) |",
              "|---|---|---|---|---|---|---|"]
        for c in CFGS[1:]:
            d = P[c]["delta_vs_v1"]
            L.append(f"| {c} | " + " | ".join(f3(d[k]["w"]) for k in ("false_merge", "false_merge_m_lightness", "false_merge_m_chromatic",
                                                                         "false_merge_b", "i_split", "i_split_cause_b")) + " |")
        L += ["", "| config | regions / image median [q10, q90; range] | largest share (median) | keep_split | merges | cannot-link refusals | veto refusals | "
              "covered Γ px v2 / v1 rule | coverage band | small | sky | any |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in CFGS:
            g, f = P[c]["regions"], P[c]
            cs = f"{g['covered_share_of_v1_rule']:.3f}" if "covered_share_of_v1_rule" in g else "1 (v1)"
            L.append(f"| {c} | {g['n_median']:.0f} [{g['n_q10']:.0f}, {g['n_q90']:.0f}; {g['n_min']:.0f}–{g['n_max']:.0f}] | {g['largest_share_median']:.3f} | "
                     f"{g['n_keep_split']} | {g['n_merge']} | {g['n_cannot_link']} | {g['n_appearance_veto']} | {cs} | "
                     + " | ".join(f"{f[f'coverage_{k}']['w']['value']:.3f}" for k in MASKS) + " |")
        n = P["v1"]
        L += ["", f"Pairs: m {n['false_merge_m']['w']['n']} (lightness-like {n['false_merge_m_lightness']['w']['n']}, chromatic "
              f"{n['false_merge_m_chromatic']['w']['n']}, unclassified {n['false_merge_m_unclassified']['w']['n']}), b {n['false_merge_b']['w']['n']} "
              f"(lightness-like {n['false_merge_b_lightness']['w']['n']}, chromatic {n['false_merge_b_chromatic']['w']['n']}), i {n['i_split']['w']['n']}.", ""]
        L += ["b pairs by class (weighted false merge): " + "; ".join(
            f"{c} lightness-like {P[c]['false_merge_b_lightness']['w']['value']:.3f}, chromatic {P[c]['false_merge_b_chromatic']['w']['value']:.3f}" for c in CFGS), ""]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- bundles
ALLOWED_META = {"content_hash", "groups", "region", "provenance", "created"}


def arm_of(cfg_name):
    return next(a for a in P8C.ARMS if cfg_name.startswith(a + "_regions_v2"))


def _bundle_one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import bundle_reader as BR
    from edge_pipeline import config as CF
    from edge_pipeline import pipeline as PL
    from edge_pipeline import writer as WR
    from edge_pipeline.provenance import LOCK
    cname, setname, stem, out_dir, check = job
    cfg = CF.load(P8C.DIR / f"{cname}.yaml")
    run = PL.run(cfg, setname, stem)
    b = WR.bundle_from_run(run, cfg, created=CREATED)
    b.write(out_dir)
    lock = file_sha256(LOCK)
    r = BR.read_bundle(out_dir, stem, expect_env_hash=lock)
    res = dict(config=cname, set=setname, stem=stem, content_hash=b.content_hash(), reader_ok=r["content_hash"] == b.content_hash(),
               env_hash_is_lock=b.provenance["env"]["env_hash"] == lock, region_hash=b.region["meta"]["content_hash"],
               config_hash=b.provenance["config_hash"], n_regions=int(b.region["meta"]["stats"]["n_regions"]),
               region_in_reader=r["region"] is not None and np.array_equal(r["region"]["s2"], r["group_ids"]))
    if check:
        ref = V1_BUNDLES / f"{arm_of(cname)}_regions_v1"
        with np.load(Path(out_dir) / f"{stem}.npz") as z:
            na = {k: z[k] for k in z.files}
        with np.load(ref / f"{stem}.npz") as z:
            oa = {k: z[k] for k in z.files}
        nonreg = sorted(k for k in oa if k != "group_ids" and not k.startswith("region/"))
        same = set(na) == set(oa) and all(na[k].dtype == oa[k].dtype and na[k].shape == oa[k].shape and na[k].tobytes() == oa[k].tobytes()
                                          for k in nonreg)
        s1_same = na["region/s1_units"].tobytes() == oa["region/s1_units"].tobytes()
        nm = json.loads((Path(out_dir) / f"{stem}.json").read_text())
        om = json.loads((ref / f"{stem}.json").read_text())
        meta_ok = set(nm) == set(om) and all(nm[k] == om[k] for k in om if k not in ALLOWED_META)
        pn, po = dict(nm["provenance"]), dict(om["provenance"])
        cn, co = pn.pop("components"), po.pop("components")
        for k in ("config_name", "config_hash", "config"):
            pn.pop(k), po.pop(k)
        prov_ok = pn == po and {k: v for k, v in cn.items() if k != "regions.builder"} == {k: v for k, v in co.items() if k != "regions.builder"}
        res |= dict(nonregion_identical=bool(same), n_nonregion_arrays=len(nonreg), s1_identical=bool(s1_same), meta_ok=bool(meta_ok),
                    prov_ok=bool(prov_ok), regions_differ_from_v1=bool(na["group_ids"].tobytes() != oa["group_ids"].tobytes()))
    return res


def cmd_bundles(a):
    E = json.loads((OUT_A / "eval.json").read_text())["per_image_hash"]
    names = P8C.names()
    jobs80 = SRC.jobs_42() + SRC.jobs_38()
    w = single_thread_workers(a.workers)
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(w, mp_context=ctx) as ex:
        r1 = list(ex.map(_bundle_one, [(n, s, t, str(OUT / "bundles" / n), True) for n in names for s, t in jobs80]))
    with ProcessPoolExecutor(w, mp_context=ctx) as ex:
        r2 = list(ex.map(_bundle_one, [(n, s, t, str(OUT / "bundles_run2" / n), False) for n in names for s, t in jobs80]))
    h2 = {(r["config"], r["stem"]): r["content_hash"] for r in r2}
    keys = ("reader_ok", "env_hash_is_lock", "region_in_reader", "nonregion_identical", "s1_identical", "meta_ok", "prov_ok")
    S = {}
    for n in names:
        x = [r for r in r1 if r["config"] == n]
        tl = n.split("_regions_v2_")[1]
        S[n] = dict(n=len(x), **{k: sum(r[k] for r in x) for k in keys}, determinism=sum(r["content_hash"] == h2[(n, r["stem"])] for r in x),
                    region_hash_equals_eval=sum(r["region_hash"] == E[r["stem"]][tl] for r in x),
                    regions_differ_from_v1=sum(r["regions_differ_from_v1"] for r in x), config_hash=sorted({r["config_hash"] for r in x}),
                    n_nonregion_arrays=sorted({r["n_nonregion_arrays"] for r in x}))
    by = {}
    for r in r1:
        by.setdefault((r["config"].split("_regions_v2_")[1], r["stem"]), set()).add(r["region_hash"])
    S["regions_same_across_arms"] = sum(len(v) == 1 for v in by.values())
    S["n_config_image"] = len(by)
    S["pass"] = all(S[n][k] == 80 for n in names for k in keys + ("determinism", "region_hash_equals_eval")) and \
        S["regions_same_across_arms"] == len(by) and len({S[n]["config_hash"][0] for n in names}) == len(names)
    S["sha256_sorted_content_hashes"] = {n: hashlib.sha256("\n".join(sorted(f"{r['stem']}:{r['content_hash']}" for r in r1 if r["config"] == n)).encode()).hexdigest()
                                         for n in names}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "bundles.json").write_text(json.dumps(dict(summary=S, run1=r1, run2=r2), indent=1))
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "config_hash"}) for k, v in S.items()
                      if k != "sha256_sorted_content_hashes"}, indent=1)[:4000])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("eval", "bundles"):
        p = sub.add_parser(n)
        p.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    {"eval": cmd_eval, "bundles": cmd_bundles}[a.cmd](a)


if __name__ == "__main__":
    main()
