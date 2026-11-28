#!/usr/bin/env python3
"""Phase 8b Parts T, S and G (parallel; CPU only; train + val only). Definitions: METRICS.md "Phase 8b (parallel)".

    edge_pipeline/run_cpu.sh tools/phase8b_regions.py configs                 # Part G: write the 15 v3 configs
    edge_pipeline/run_cpu.sh tools/phase8b_regions.py trace     [--workers 24] # Part T on regions v1
    edge_pipeline/run_cpu.sh tools/phase8b_regions.py blindspot [--workers 24] # Part S
    edge_pipeline/run_cpu.sh tools/phase8b_regions.py gaec      [--workers 24] # Part G evaluation (v1 + 5 betas)
    edge_pipeline/run_cpu.sh tools/phase8b_regions.py bundles   [--workers 20] # Part G bundles (15 configs x 80), gated
    edge_pipeline/run_cpu.sh tools/phase8b_regions.py s1a4      [--workers 24] # Part G conditional: S1 at marker area 4

Pairs: v1.1 i / b / m with the Phase 4b descriptors (outputs/phase4b/labels.json), Study 1 class (labels.angle_classes)
for every pair. The 42 and the 38 are reported separately. Rates: |s(4)|-weighted (primary) and unweighted ratio of sums,
95% image-bootstrap CIs (harness.boot_index). Outputs under outputs/phase8b/.
"""

import argparse
import hashlib
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase8a_regions_v2 import paired, rate, single_thread_workers  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import file_sha256  # noqa: E402

OUT = SRC.OUT / "phase8b"
LABELS = SRC.OUT / "phase4b" / "labels.json"
V1CFG = SRC.ROOT / "configs" / "working_default_regions_v1.yaml"
V1_BUNDLES = SRC.OUT / "bundles"
P8A = SRC.OUT / "phase8a"
ARMS = ("working_default", "working_default_nolap", "illum_only")
BETAS = (0.5, 1.0, 2.0, 4.0, 8.0)
CFG_DIR = SRC.ROOT / "configs" / "phase8b"
CLASSES = ("a", "b3", "b4", "b1", "b2", "c", "d")
NEAR_GREY_DEG = 10.0
CREATED = "2026-11-28T00:00:00"


def bname(b):
    return f"b{b:g}"


def cfg_names():
    return [f"{a}_regions_v3_{bname(b)}" for a in ARMS for b in BETAS]


def labels():
    L = json.loads(LABELS.read_text())
    if not L["summary"]["pass"]:
        raise SystemExit("labels.json gate failed")
    return {(r["set"], r["stem"]): r["v11"] for r in L["images"]}


def pool(fn, jobs, workers):
    with ProcessPoolExecutor(single_thread_workers(workers), mp_context=multiprocessing.get_context("spawn")) as ex:
        return list(ex.map(fn, jobs))


def sets_of(res):
    return {"42": [r for r in res if r["set"] != SRC.FRESH_SET], "38": [r for r in res if r["set"] == SRC.FRESH_SET]}


def f3(d):
    return f"{d['value']:.3f} [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]"


# ---------------------------------------------------------------- configs (Part G)
def cmd_configs(a):
    from edge_pipeline import config as CF
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    v1h = set()
    for arm in ARMS:
        src = (SRC.ROOT / "configs" / f"{arm}_regions_v1.yaml").read_text().splitlines()
        v1h.add(CF.config_hash(CF.load(SRC.ROOT / "configs" / f"{arm}_regions_v1.yaml")))
        k = 0
        while k < len(src) and src[k].startswith("#"):
            k += 1
        for b in BETAS:
            nm = f"{arm}_regions_v3_{bname(b)}"
            out = [f"# {nm}: {arm}_regions_v1 with region builder v3 (Phase 8b Part G, parallel): the S2 merge is greedy additive",
                   f"# edge contraction with beta {b:g}; S1, coverage and masks as v1. Not adopted."]
            seen = dict(name=0, source=0, version=0, sat=0)
            for ln in src[k:]:
                s = ln.strip()
                ind = ln[:len(ln) - len(ln.lstrip())]
                if s.startswith("name:"):
                    ln, seen["name"] = f"name: {nm}", 1
                elif s.startswith("source: region_builder_v1"):
                    ln, seen["source"] = f"{ind}source: region_builder_v3             # region builder v3 (Phase 8b Part G); a loss input only", 1
                elif s.startswith('version: "1.0"'):
                    ln, seen["version"] = ln.replace('"1.0"', '"3.0"', 1), 1
                out.append(ln)
                if s.startswith("sat_threshold:"):
                    out += [f"{ind}merge_rule: gaec", f"{ind}beta: {float(b)}"]
                    seen["sat"] = 1
            if not all(seen.values()):
                raise SystemExit(f"{arm}: template lines missing {seen}")
            (CFG_DIR / f"{nm}.yaml").write_text("\n".join(out) + "\n")
    hs = {}
    for nm in cfg_names():
        cfg = CF.load(CFG_DIR / f"{nm}.yaml")
        cfg.validate()
        bd = cfg.policy.regions.builder
        assert (bd.merge_rule, bd.coverage, bd.h, bd.version) == ("gaec", "v1", 0.5, "3.0")
        hs[nm] = CF.config_hash(cfg)
        print(nm, hs[nm])
    assert len(set(hs.values())) == len(hs) and not set(hs.values()) & v1h
    print("15 distinct config hashes, none equal to a v1 hash")


# ---------------------------------------------------------------- per-image region work (Parts T and G)
def _regions_one(job):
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
    setname, stem, pairs, betas = job
    cfg = CF.load(V1CFG)
    run = PL.run(cfg, setname, stem)
    ev, _, prov = AD.load(setname, stem)
    prm1 = cfg.policy.regions.builder
    im, mat, occ, sky = PL.region_inputs(setname, stem, ev, run.graph, prm1)
    units, key = RE.load_s1(stem, prm1, prov["inputs"])
    base = RE.unit_stats(units, im, prm1)
    core = RE.unit_core(units, im, prm1)
    v1_bundle = json.loads((V1_BUNDLES / "working_default_regions_v1" / f"{stem}.json").read_text())["region"]["content_hash"]
    outs = {"v1": run.regions}
    for b in betas:
        p = dataclasses.replace(prm1, version="3.0", merge_rule="gaec", beta=float(b))
        outs[bname(b)] = RE.build(units, mat, occ, sky, im, p, False, key, RE.prepare(units, mat, occ, im, p, False, None, base))
    ang = LB.angle_classes(setname, stem, pairs)
    P = [dict(p, mcls=ang[p["t"]][1]) for p in pairs]
    recs = {p["t"]: dict(t=p["t"], type=p["type"], w4=p["w4"], cls=p["mcls"], q={k: float(v) for k, v in p["q"].items()},
                         cfg={}) for p in P}
    summ = {}
    for name, o in outs.items():
        cells = RV.pair_cells(o.s2, P)
        tr = ST.Tracer(o, units, mat, im, core, prm1, "v1" if name == "v1" else "v3")
        split_i = [p for p in P if p["type"] == "i" and cells[p["t"]]["isplit"]]
        if name == "v1":
            interest = set()
            for p in split_i:
                for x in tr.crossings(p["q"]):
                    interest.add((min(x["R1"], x["R2"]), max(x["R1"], x["R2"])))
            tr.replay(interest)
        fmr = ST.fm_regions(cells)
        for t, c in cells.items():
            recs[t]["cfg"][name] = dict(fm=c["fm"], isplit=c["isplit"])
        for p in split_i:
            cls, rec = tr.classify(p, fmr)
            recs[p["t"]]["cfg"][name]["tcls"] = cls
            if name == "v1":
                recs[p["t"]]["trace"] = rec
        summ[name] = dict(regions=RV.region_summary(o.s2, prm1.A_min_frac), n_merge=int(o.stats["n_merge"]), hash=o.content_hash())
    return dict(set=setname, stem=stem, recs=list(recs.values()), summ=summ, v1_hash_equal=outs["v1"].content_hash() == v1_bundle)


def class_rates(res, name):
    out = {"i_split": rate(res, lambda r: r["type"] == "i", lambda r: r["cfg"][name]["isplit"])}
    for c in CLASSES:
        out[c] = rate(res, lambda r: r["type"] == "i", lambda r, c=c: r["cfg"][name]["isplit"] and r["cfg"][name].get("tcls") == c)
    out["b_total"] = rate(res, lambda r: r["type"] == "i",
                          lambda r: r["cfg"][name]["isplit"] and r["cfg"][name].get("tcls", "")[:1] == "b")
    return out


def fm_rates(res, name):
    F = {"false_merge": lambda r: r["type"] in ("m", "b"), "m": lambda r: r["type"] == "m", "b": lambda r: r["type"] == "b",
         "m_lightness": lambda r: r["type"] == "m" and r["cls"] == "lightness", "m_chromatic": lambda r: r["type"] == "m" and r["cls"] == "chromatic",
         "b_lightness": lambda r: r["type"] == "b" and r["cls"] == "lightness", "b_chromatic": lambda r: r["type"] == "b" and r["cls"] == "chromatic"}
    return {k: rate(res, den, lambda r, name=name: r["cfg"][name]["fm"]) for k, den in F.items()}


def trace_details(res):
    """Per class: the trace fields of the deciding crossing (v1), and 3 examples (largest w4)."""
    out = {}
    for c in CLASSES:
        R = [(R_["stem"], r) for R_ in res for r in R_["recs"] if r["type"] == "i" and r["cfg"]["v1"].get("tcls") == c]
        tr = [r["trace"] for _, r in R if r.get("trace")]
        num = lambda k: [x[k] for x in tr if x.get(k) is not None and np.isfinite(x[k])]
        q = lambda v: [float(np.percentile(v, p)) for p in (25, 50, 75)] if v else None
        ex = sorted(R, key=lambda sr: -sr[1]["w4"])[:3]
        out[c] = dict(n=len(R), w=float(sum(r["w4"] for _, r in R)),
                      blocking_covered_sum_q=q(num("blocking_covered_sum")), cross_covered_q=q(num("cross_covered")),
                      dist_contour_px_q=q(num("dist_contour_px")), n_blocking_q=q(num("n_blocking")),
                      false_merge=sum(x["false_merge"] for x in tr), false_merge_lightness=sum(x["false_merge_lightness"] for x in tr),
                      straddle=sum(x["straddle"] for x in tr), direct=sum(x["direct"] for x in tr),
                      log_consistent=sum(x.get("log_consistent", False) for x in tr), n_refusals_q=q(num("n_refusals")),
                      last_outcome={str(k): sum(1 for x in tr if x.get("last_outcome") == k) for k in (None, 1, 2)},
                      examples=[dict(stem=s, t=r["t"], w4=r["w4"], A=dict(x=r["q"]["a_col"], y=r["q"]["a_row"]),
                                     B=dict(x=r["q"]["b_col"], y=r["q"]["b_row"]), edge_pos=None,
                                     crossing_rc=r["trace"]["crossing"] if r.get("trace") else None) for s, r in ex])
    return out


def cmd_trace(a):
    T = labels()
    res = pool(_regions_one, [(s, st, T[(s, st)], ()) for s, st in SRC.jobs_42() + SRC.jobs_38()], a.workers)
    S = dict(v1_hash_equal=sum(r["v1_hash_equal"] for r in res), per_set={})
    for k, R in sets_of(res).items():
        S["per_set"][k] = dict(classes=class_rates(R, "v1"), details=trace_details(R), false_merges=fm_rates(R, "v1"))
    b3 = {k: v["classes"]["b3"]["w"]["value"] for k, v in S["per_set"].items()}
    S["b3_share_w"] = b3
    S["conditional_s1_a4_triggered"] = any(v > 0.05 for v in b3.values())
    d = OUT / "trace"
    d.mkdir(parents=True, exist_ok=True)
    (d / "records.json").write_text(json.dumps([{k: r[k] for k in ("set", "stem", "recs")} for r in res]))
    txt = json.dumps(S, indent=1, default=float)
    (d / "trace.json").write_text(txt)
    (d / "trace.md").write_text(render_trace(S, hashlib.sha256(txt.encode()).hexdigest()))
    print(json.dumps(dict(v1_hash_equal=S["v1_hash_equal"], b3=b3, triggered=S["conditional_s1_a4_triggered"]), indent=1))


def render_trace(S, sha):
    L = ["# Phase 8b Part T: i splits of regions v1 traced to their refused merges", "",
         f"trace.json SHA-256 `{sha}`. v1 rebuilt equals the v1 bundles' region hash on {S['v1_hash_equal']} / 80.",
         "Shares are of all i pairs (the i-split rate decomposed), |s(4)|-weighted [95% CI]; counts in brackets. "
         f"Conditional (b3 > 0.05 of i weight on either set): **{S['conditional_s1_a4_triggered']}** (b3: {S['b3_share_w']}).", ""]
    for st, P in S["per_set"].items():
        C, D = P["classes"], P["details"]
        L += [f"## The {st}", "", f"i split {f3(C['i_split']['w'])} ({C['i_split']['u']['value']:.3f}); of which b (b1–b4) {C['b_total']['w']['value']:.3f}.", "",
              "| class | share of i weight [CI] | pairs | direct | false merge (lightness-like) | straddle | covered px of blocking edges q25/50/75 | "
              "contour distance px q25/50/75 | last log outcome (none / cl / veto) | log consistent |", "|---|---|---|---|---|---|---|---|---|---|"]
        for c in CLASSES:
            d = D[c]
            fq = lambda v: "—" if v is None else " / ".join(f"{x:.1f}" for x in v)
            L.append(f"| {c} | {f3(C[c]['w'])} | {d['n']} | {d['direct']} | {d['false_merge']} ({d['false_merge_lightness']}) | {d['straddle']} | "
                     f"{fq(d['blocking_covered_sum_q'])} | {fq(d['dist_contour_px_q'])} | {d['last_outcome']['None']} / {d['last_outcome']['1']} / "
                     f"{d['last_outcome']['2']} | {d['log_consistent']} |")
        L += ["", "Examples (largest |s(4)|; image coordinates x = col, y = row):", ""]
        for c in CLASSES:
            for e in D[c]["examples"]:
                L.append(f"- {c}: {e['stem']} t={e['t']} A ({e['A']['x']:.0f}, {e['A']['y']:.0f}) B ({e['B']['x']:.0f}, {e['B']['y']:.0f}); "
                         f"crossing (row, col) {e['crossing_rc']}; w4 {e['w4']:.3f}")
        L.append("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- Part S
def _isd_one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import bundle as BU
    from edge_pipeline import harness as HA
    from edge_pipeline import labels as LB
    setname, stem, pairs = job
    ang = LB.angle_classes(setname, stem, pairs)
    out = dict(set=setname, stem=stem, split=SRC.split_of(stem), arms={})
    for arm in ARMS:
        b = BU.read(V1_BUNDLES / f"{arm}_regions_v1", stem)
        if arm == ARMS[0]:
            n = b.isd.astype(np.float64).reshape(-1, 3)
            g = np.ones(3) / np.sqrt(3)
            out["isd_grey_deg_median"] = float(np.median(np.degrees(np.arccos(np.clip(n @ g / np.linalg.norm(n, axis=1), -1, 1)))))
        cells = HA.combined_cells(b.w, [p for p in pairs if p["type"] == "m"])
        out["arms"][arm] = [dict(t=t, w4=c["w4"], cls=ang[t][1], relaxed=c["wrel_long"]) for t, c in cells.items()]
    return out


def cmd_blindspot(a):
    T = labels()
    jobs = [(s, st, T[(s, st)]) for s, st in SRC.jobs_42() + SRC.jobs_38()]
    res = pool(_isd_one, jobs, a.workers)
    near = {r["stem"]: r["isd_grey_deg_median"] <= NEAR_GREY_DEG for r in res}
    angles = {r["stem"]: r["isd_grey_deg_median"] for r in res}
    S = dict(threshold_deg=NEAR_GREY_DEG, angles=angles, n_images=len(res), n_near=int(sum(near.values())),
             share_near=float(np.mean(list(near.values()))),
             angle_q=[float(np.percentile(list(angles.values()), p)) for p in (0, 10, 25, 50, 75, 90, 100)],
             by_set={k: dict(n=len(v), n_near=int(sum(near[r["stem"]] for r in v))) for k, v in sets_of(res).items()},
             by_split={sp: dict(n=sum(1 for r in res if r["split"] == sp), n_near=int(sum(near[r["stem"]] for r in res if r["split"] == sp)))
                       for sp in ("train", "val")})

    def split_share(items):
        """items: [(stem, w4, error, lightness)] -> share of the lightness-like error weight (and count) in near-grey images."""
        e = [(s, w) for s, w, err, lt in items if err and lt]
        tot_w, tot_n = sum(w for _, w in e), len(e)
        nw, nn = sum(w for s, w in e if near[s]), sum(1 for s, _ in e if near[s])
        den = [(s, w) for s, w, _, lt in items if lt]
        rate_in = lambda f: (sum(w for s, w, err, lt in items if lt and err and f(s)) / max(sum(w for s, w, err, lt in items if lt and f(s)), 1e-12))
        return dict(err_weight=tot_w, err_count=tot_n, share_near_w=nw / tot_w if tot_w else float("nan"),
                    share_near_n=nn / tot_n if tot_n else float("nan"), lightness_pairs=len(den),
                    lightness_pairs_near=sum(1 for s, _ in den if near[s]),
                    rate_near_w=rate_in(lambda s: near[s]), rate_beyond_w=rate_in(lambda s: not near[s]))

    A = json.loads((P8A / "regions_v2" / "records.json").read_text())
    S["region_false_merges"] = {t: split_share([(R["stem"], r["w4"], r["cfg"]["v1"]["fm"], r["cls"] == "lightness")
                                                for R in A for r in R["recs"] if r["type"] == t]) for t in ("m", "b")}
    S["relaxed_m"] = {arm: split_share([(r["stem"], c["w4"], c["relaxed"], c["cls"] == "lightness") for r in res for c in r["arms"][arm]])
                      for arm in ARMS}
    Lk = json.loads((P8A / "linking" / "records.json").read_text())
    cfgs = list(Lk[0]["recs"][0]["cfg"].keys()) if Lk and Lk[0]["recs"] else []
    S["linking_false_links"] = {}
    for nm in cfgs:
        items = [(R["stem"], 1.0, r["cfg"][nm][0], r["cls"] == "lightness") for R in Lk for r in R["recs"]
                 if r["type"] in ("m", "d_L") and r["ua"] > 0 and r["ub"] > 0 and r["ua"] != r["ub"]]
        S["linking_false_links"][nm] = split_share(items)
    d = OUT / "blindspot"
    d.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(S, indent=1, default=float)
    (d / "blindspot.json").write_text(txt)
    (d / "blindspot.md").write_text(render_blind(S, hashlib.sha256(txt.encode()).hexdigest()))
    print(json.dumps({k: S[k] for k in ("n_images", "n_near", "share_near", "angle_q", "by_set")}, indent=1))


def render_blind(S, sha):
    q = S["angle_q"]
    L = ["# Phase 8b Part S: the lightness blind spot", "", f"blindspot.json SHA-256 `{sha}`.", "",
         f"Per-image ISD angle from grey (median over the bundle isd map), train + val ({S['n_images']} images): min {q[0]:.1f}°, q10 {q[1]:.1f}°, "
         f"q25 {q[2]:.1f}°, median {q[3]:.1f}°, q75 {q[4]:.1f}°, q90 {q[5]:.1f}°, max {q[6]:.1f}°. Within {S['threshold_deg']:g}° of grey: "
         f"{S['n_near']} / {S['n_images']} ({S['share_near']:.3f}); the 42: {S['by_set']['42']}, the 38: {S['by_set']['38']}; "
         f"train {S['by_split']['train']}, val {S['by_split']['val']}.", "",
         "Lightness-like errors: share in near-grey images (weighted by |s(4)|; d pairs and linking unweighted), counts, and the "
         "lightness-like error rate inside each image group.", "",
         "| error | lightness-like errors (weight; count) | share in near-grey images (w / n) | rate near (w) | rate beyond (w) |", "|---|---|---|---|---|"]
    row = lambda nm, x: L.append(f"| {nm} | {x['err_weight']:.1f}; {x['err_count']} | {x['share_near_w']:.3f} / {x['share_near_n']:.3f} | "
                                 f"{x['rate_near_w']:.3f} | {x['rate_beyond_w']:.3f} |")
    for t in ("m", "b"):
        row(f"region false merge, {t} (regions v1)", S["region_false_merges"][t])
    for arm, x in S["relaxed_m"].items():
        row(f"relaxed m (combined, pass/fail long), {arm}", x)
    for nm, x in S["linking_false_links"].items():
        row(f"8a linking false links m + d_L (unit level), {nm}", x)
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- Part G
def cmd_gaec(a):
    T = labels()
    res = pool(_regions_one, [(s, st, T[(s, st)], BETAS) for s, st in SRC.jobs_42() + SRC.jobs_38()], a.workers)
    names = ["v1"] + [bname(b) for b in BETAS]
    S = dict(v1_hash_equal=sum(r["v1_hash_equal"] for r in res), per_set={},
             per_image_hash={r["stem"]: {k: v["hash"] for k, v in r["summ"].items()} for r in res})
    for k, R in sets_of(res).items():
        P = {}
        for nm in names:
            n = np.array([r["summ"][nm]["regions"]["n_regions"] for r in R], float)
            P[nm] = dict(false_merges=fm_rates(R, nm), classes=class_rates(R, nm),
                         regions=dict(n_median=float(np.median(n)), n_q10=float(np.percentile(n, 10)), n_q90=float(np.percentile(n, 90)),
                                      n_min=float(n.min()), n_max=float(n.max()),
                                      largest_share_median=float(np.median([r["summ"][nm]["regions"]["area_frac_max"] for r in R]))))
            if nm != "v1":
                P[nm]["delta_vs_v1"] = {
                    "false_merge": paired(R, lambda r: r["type"] in ("m", "b"), lambda r: r["cfg"]["v1"]["fm"], lambda r, nm=nm: r["cfg"][nm]["fm"]),
                    "m_lightness": paired(R, lambda r: r["type"] == "m" and r["cls"] == "lightness", lambda r: r["cfg"]["v1"]["fm"], lambda r, nm=nm: r["cfg"][nm]["fm"]),
                    "m_chromatic": paired(R, lambda r: r["type"] == "m" and r["cls"] == "chromatic", lambda r: r["cfg"]["v1"]["fm"], lambda r, nm=nm: r["cfg"][nm]["fm"]),
                    "b": paired(R, lambda r: r["type"] == "b", lambda r: r["cfg"]["v1"]["fm"], lambda r, nm=nm: r["cfg"][nm]["fm"]),
                    "i_split": paired(R, lambda r: r["type"] == "i", lambda r: r["cfg"]["v1"]["isplit"], lambda r, nm=nm: r["cfg"][nm]["isplit"])}
        S["per_set"][k] = P
    d = OUT / "gaec"
    d.mkdir(parents=True, exist_ok=True)
    (d / "records.json").write_text(json.dumps([{k: r[k] for k in ("set", "stem", "recs")} for r in res]))
    txt = json.dumps(S, indent=1, default=float)
    (d / "gaec.json").write_text(txt)
    (d / "gaec.md").write_text(render_gaec(S, names, hashlib.sha256(txt.encode()).hexdigest()))
    print(json.dumps(dict(v1_hash_equal=S["v1_hash_equal"]), indent=1))


def render_gaec(S, names, sha):
    L = ["# Phase 8b Part G: builder v3 (greedy additive edge contraction), descriptive; no selection", "",
         f"gaec.json SHA-256 `{sha}`. v1 rebuilt equals the v1 bundles' region hash on {S['v1_hash_equal']} / 80. "
         "Weighted rates [95% CI]; unweighted in brackets. i splits re-classified with Part T's classes (v3: final-state repulsion).", ""]
    for st, P in S["per_set"].items():
        L += [f"## The {st}", "", "| config | false merge m+b | m lightness-like | m chromatic | b | b lightness-like / chromatic | i split | "
              + " | ".join(CLASSES) + " | regions / image median [q10, q90] |", "|" + "---|" * (8 + len(CLASSES))]
        for nm in names:
            F, C, g = P[nm]["false_merges"], P[nm]["classes"], P[nm]["regions"]
            L.append(f"| {nm} | {f3(F['false_merge']['w'])} ({F['false_merge']['u']['value']:.3f}) | {f3(F['m_lightness']['w'])} | {f3(F['m_chromatic']['w'])} | "
                     f"{f3(F['b']['w'])} | {F['b_lightness']['w']['value']:.3f} / {F['b_chromatic']['w']['value']:.3f} | {f3(C['i_split']['w'])} "
                     f"({C['i_split']['u']['value']:.3f}) | " + " | ".join(f"{C[c]['w']['value']:.3f}" for c in CLASSES)
                     + f" | {g['n_median']:.0f} [{g['n_q10']:.0f}, {g['n_q90']:.0f}] |")
        L += ["", "Paired Δ (v3 − v1), weighted [95% CI]:", "", "| config | Δ false merge | Δ m lightness | Δ m chromatic | Δ b | Δ i split |", "|---|---|---|---|---|---|"]
        for nm in names[1:]:
            D = P[nm]["delta_vs_v1"]
            L.append(f"| {nm} | " + " | ".join(f3(D[k]["w"]) for k in ("false_merge", "m_lightness", "m_chromatic", "b", "i_split")) + " |")
        L.append("")
    return "\n".join(L) + "\n"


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
        arm = next(x for x in ARMS if cname.startswith(x + "_regions_v3"))
        ref = V1_BUNDLES / f"{arm}_regions_v1"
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
        res |= dict(nonregion_identical=bool(same), n_nonregion_arrays=len(nonreg),
                    s1_identical=na["region/s1_units"].tobytes() == oa["region/s1_units"].tobytes(), meta_ok=bool(meta_ok), prov_ok=bool(prov_ok))
    return res


def cmd_bundles(a):
    E = json.loads((OUT / "gaec" / "gaec.json").read_text())["per_image_hash"]
    names = cfg_names()
    jobs80 = SRC.jobs_42() + SRC.jobs_38()
    r1 = pool(_bundle_one, [(n, s, t, str(OUT / "bundles" / n), True) for n in names for s, t in jobs80], a.workers)
    r2 = pool(_bundle_one, [(n, s, t, str(OUT / "bundles_run2" / n), False) for n in names for s, t in jobs80], a.workers)
    h2 = {(r["config"], r["stem"]): r["content_hash"] for r in r2}
    keys = ("reader_ok", "env_hash_is_lock", "region_in_reader", "nonregion_identical", "s1_identical", "meta_ok", "prov_ok")
    S = {}
    for n in names:
        x = [r for r in r1 if r["config"] == n]
        b = n.split("_regions_v3_")[1]
        S[n] = dict(n=len(x), **{k: sum(r[k] for r in x) for k in keys}, determinism=sum(r["content_hash"] == h2[(n, r["stem"])] for r in x),
                    region_hash_equals_eval=sum(r["region_hash"] == E[r["stem"]][b] for r in x), config_hash=sorted({r["config_hash"] for r in x}),
                    sha256_sorted_content_hashes=hashlib.sha256("\n".join(sorted(f"{r['stem']}:{r['content_hash']}" for r in x)).encode()).hexdigest())
    by = {}
    for r in r1:
        by.setdefault((r["config"].split("_regions_v3_")[1], r["stem"]), set()).add(r["region_hash"])
    S["regions_same_across_arms"] = sum(len(v) == 1 for v in by.values())
    S["n_config_image"] = len(by)
    S["pass"] = all(S[n][k] == 80 for n in names for k in keys + ("determinism", "region_hash_equals_eval")) and \
        S["regions_same_across_arms"] == len(by) and len({S[n]["config_hash"][0] for n in names}) == len(names)
    (OUT / "bundles.json").write_text(json.dumps(dict(summary=S, run1=r1, run2=r2), indent=1))
    print(json.dumps(dict(pass_=S["pass"], same_across_arms=S["regions_same_across_arms"]), indent=1))


# ---------------------------------------------------------------- Part G conditional: S1 with a 4 px minimum marker area
S1A4 = OUT / "s1"
AREA = 4


def _a4_one(job):
    """Regions v1's rule (h 0.5, L_min 8, phi 0.5; constrained merge) on the area-4 S1 units; region-level metrics only."""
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
    prm = dataclasses.replace(cfg.policy.regions.builder, min_marker_area=AREA)
    im, mat, occ, sky = PL.region_inputs(setname, stem, ev, run.graph, prm)
    units, key = RE.load_s1(stem, prm, prov["inputs"], root=S1A4)
    o = RE.build(units, mat, occ, sky, im, prm, False, key)
    ang = LB.angle_classes(setname, stem, pairs)
    P = [dict(p, mcls=ang[p["t"]][1]) for p in pairs]
    recs = {p["t"]: dict(t=p["t"], type=p["type"], w4=p["w4"], cls=p["mcls"], cfg={}) for p in P}
    for name, oo, uu in (("v1", run.regions, run.regions.s1), ("a4", o, units)):
        cells = RV.pair_cells(oo.s2, P)
        tr = ST.Tracer(oo, uu, mat, im, RE.unit_core(uu, im, prm), prm, "v1")
        split_i = [p for p in P if p["type"] == "i" and cells[p["t"]]["isplit"]]
        tr.replay({(min(x["R1"], x["R2"]), max(x["R1"], x["R2"])) for p in split_i for x in tr.crossings(p["q"])})
        fmr = ST.fm_regions(cells)
        for t, c in cells.items():
            recs[t]["cfg"][name] = dict(fm=c["fm"], isplit=c["isplit"])
        for p in split_i:
            recs[p["t"]]["cfg"][name]["tcls"] = tr.classify(p, fmr)[0]
    summ = {nm: dict(regions=RV.region_summary(x.s2, prm.A_min_frac), n_units=int(x.s1.max())) for nm, x in (("v1", run.regions), ("a4", o))}
    return dict(set=setname, stem=stem, recs=list(recs.values()), summ=summ)


def cmd_s1a4(a):
    import os
    import subprocess
    import phase4c_s1 as P4S
    S1A4.mkdir(parents=True, exist_ok=True)
    w = single_thread_workers(a.workers)
    J = dict(out=str(S1A4), workers=w, h_grid=[0.5], min_marker_area=AREA, jobs=P4S.jobs(["42", "38"]),
             result=str(S1A4 / "s1_worker_result.json"))
    (S1A4 / "s1_jobs.json").write_text(json.dumps(J, indent=1))
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    py = SRC.CODEBASE / "edges" / ".venv" / "bin" / "python"           # the edges env, called directly (no uv sync)
    subprocess.run([str(py), str(Path(__file__).resolve().with_name("s1_worker.py")), str(S1A4 / "s1_jobs.json")],
                   cwd=SRC.CODEBASE, env=env, check=True)
    W = json.loads((S1A4 / "s1_worker_result.json").read_text())
    T = labels()
    res = pool(_a4_one, [(s, st, T[(s, st)]) for s, st in SRC.jobs_42() + SRC.jobs_38()], a.workers)
    S = dict(n_s1=len(W), probe_test4_equal=sum(r["probe_eq"] for r in W), per_set={})
    for k, R in sets_of(res).items():
        P = {}
        for nm in ("v1", "a4"):
            n = np.array([r["summ"][nm]["regions"]["n_regions"] for r in R], float)
            u = np.array([r["summ"][nm]["n_units"] for r in R], float)
            P[nm] = dict(false_merges=fm_rates(R, nm), classes=class_rates(R, nm), regions_median=float(np.median(n)), units_median=float(np.median(u)))
        P["delta"] = {"false_merge": paired(R, lambda r: r["type"] in ("m", "b"), lambda r: r["cfg"]["v1"]["fm"], lambda r: r["cfg"]["a4"]["fm"]),
                      "i_split": paired(R, lambda r: r["type"] == "i", lambda r: r["cfg"]["v1"]["isplit"], lambda r: r["cfg"]["a4"]["isplit"]),
                      "b3": paired(R, lambda r: r["type"] == "i", lambda r: r["cfg"]["v1"].get("tcls") == "b3", lambda r: r["cfg"]["a4"].get("tcls") == "b3")}
        S["per_set"][k] = P
    txt = json.dumps(S, indent=1, default=float)
    (OUT / "s1a4.json").write_text(txt)
    L = ["# Phase 8b Part G conditional: S1 with a 4 px minimum marker area under v1's S2 rule (region level only)", "",
         f"s1a4.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`. S1 caches {S['n_s1']} (probe check {S['probe_test4_equal']} / {S['n_s1']}).", ""]
    for k, P in S["per_set"].items():
        L += [f"## The {k}", "", "| S1 | units / image (median) | regions / image (median) | false merge m+b | m lightness | m chromatic | b | i split | "
              + " | ".join(CLASSES) + " |", "|" + "---|" * (8 + len(CLASSES))]
        for nm in ("v1", "a4"):
            F, C = P[nm]["false_merges"], P[nm]["classes"]
            L.append(f"| {nm} | {P[nm]['units_median']:.0f} | {P[nm]['regions_median']:.0f} | {f3(F['false_merge']['w'])} | {f3(F['m_lightness']['w'])} | "
                     f"{f3(F['m_chromatic']['w'])} | {f3(F['b']['w'])} | {f3(C['i_split']['w'])} | " + " | ".join(f"{C[c]['w']['value']:.3f}" for c in CLASSES) + " |")
        D = P["delta"]
        L += ["", f"Paired Δ (a4 − v1), weighted: false merge {f3(D['false_merge']['w'])}; i split {f3(D['i_split']['w'])}; b3 {f3(D['b3']['w'])}.", ""]
    (OUT / "s1a4.md").write_text("\n".join(L) + "\n")
    print(json.dumps({k: {kk: (vv["w"]["value"] if isinstance(vv, dict) and "w" in vv else None) for kk, vv in P["delta"].items()} for k, P in S["per_set"].items()}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("configs", "trace", "blindspot", "gaec", "bundles", "s1a4"):
        p = sub.add_parser(n)
        p.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    dict(configs=cmd_configs, trace=cmd_trace, blindspot=cmd_blindspot, gaec=cmd_gaec, bundles=cmd_bundles, s1a4=cmd_s1a4)[a.cmd](a)


if __name__ == "__main__":
    main()
