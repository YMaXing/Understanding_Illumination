#!/usr/bin/env python3
"""Phase 8e (parallel; CPU only; train + val only). Definitions: METRICS.md "Phase 8e (parallel)". Outputs under
outputs/phase8e/.

    edge_pipeline/run_cpu.sh tools/phase8e.py eval   --part A|B|C [--workers 24]   # region-level evaluation
    edge_pipeline/run_cpu.sh tools/phase8e.py ctrain [--workers 24]                # Part C features, models, thresholds
    edge_pipeline/run_cpu.sh tools/phase8e.py link   [--workers 24]                # Part D linking, selection
    edge_pipeline/run_cpu.sh tools/phase8e.py configs --part A|B|C|D               # bundle configs
    edge_pipeline/run_cpu.sh tools/phase8e.py bundles --part A|B|C|D [--workers 20]
    edge_pipeline/run_cpu.sh tools/phase8e.py sun    [--workers 24]                # Part E
"""

import argparse
import dataclasses
import hashlib
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase8a_regions_v2 import paired, rate  # noqa: E402
from phase8b_regions import CLASSES, class_rates, fm_rates, labels, pool, sets_of  # noqa: E402
from phase8a_linking import d_kind  # noqa: E402
from phase8b_linking import metrics as link_metrics  # noqa: E402
from edge_pipeline import cues as CU  # noqa: E402
from edge_pipeline import harness as HA  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import file_sha256  # noqa: E402

OUT = SRC.OUT / "phase8e"
V1CFG = SRC.ROOT / "configs" / "working_default_regions_v1.yaml"
V1B = SRC.OUT / "bundles" / "working_default_regions_v1"
TRACE = SRC.OUT / "phase8b" / "trace" / "records.json"
CFG_DIR = SRC.ROOT / "configs" / "phase8e"
SCORE = OUT / "score"
ARMS = ("working_default", "working_default_nolap", "illum_only")
A_DELTAS = (0.5, 0.75, 1.0)
LINK_GRID = list(product((0.3, 0.5), (2.0, 1.0), ("average", "complete")))
LINK_BASES = ("v1", "A_d0.5", "A_d1")
FL_MAX, DL_MAX = 0.05, 2
CREATED = "2026-11-28T00:00:00"


def a_name(d, b):
    return f"A_d{d:g}" + ("_bound" if b else "")


def variant_fields(name):
    """Builder fields (beyond v1's) of a named variant."""
    if name.startswith("A_"):
        d = float(name.split("_d")[1].split("_")[0])
        return dict(extra_keep="depth", depth_keep_delta=d, depth_keep_bound=name.endswith("_bound"))
    if name == "B_repair":
        return dict(merge_rule="tiered", order="v1", repair_mode="p2_only", repair=True)
    if name.startswith("C_"):
        _, model, fpr = name.split("_")
        return dict(extra_keep="score", score_model=model, score_fpr=float(fpr[3:]))
    if name.startswith("D_"):
        base, cfg = name[2:].split("__")
        dl, tc, m = cfg.split("_")
        f = {} if base == "v1" else variant_fields(base)
        return f | dict(link=True, link_delta=float(dl[2:]), link_tau_c=float(tc[2:]), link_method=m)
    raise KeyError(name)


def link_name(dl, tc, m):
    return f"dl{dl:g}_tc{tc:g}_{m}"


def prm_of(prm1, name):
    return dataclasses.replace(prm1, version="4.0", **variant_fields(name))


def part_variants(part):
    if part == "A":
        return [a_name(d, b) for d in A_DELTAS for b in (False, True)]
    if part == "B":
        return ["B_repair"]
    if part == "C":
        sel = json.loads((SCORE / "selection.json").read_text())
        return [f"C_{sel['model']}_fpr{f:g}" for f in (0.01, 0.05)]
    if part == "D":
        sel = json.loads((OUT / "link" / "link.json").read_text())["pick"]
        return [f"D_{b}__{sel[b]}" for b in LINK_BASES if sel.get(b)]
    raise KeyError(part)


# ---------------------------------------------------------------- per-image region context
def image_context(setname, stem):
    from edge_pipeline import adapters as AD
    from edge_pipeline import config as CF
    from edge_pipeline import pipeline as PL
    from edge_pipeline import regions as RE
    from edge_pipeline import regions_v4 as R4
    cfg = CF.load(V1CFG)
    run = PL.run(cfg, setname, stem)
    ev, _, prov = AD.load(setname, stem)
    prm1 = cfg.policy.regions.builder
    im, mat, occ, sky = PL.region_inputs(setname, stem, ev, run.graph, prm1)
    units, key = RE.load_s1(stem, prm1, prov["inputs"])
    base = RE.unit_stats(units, im, prm1)
    prep = RE.prepare(units, mat, occ, im, prm1, False, None, base)
    extra = dict(relaxed=run.out.relaxed, h29=ev.get("mat.edges_h29"), rho=R4.load_rho(stem), ev=ev, stem=stem)
    return dict(run=run, ev=ev, prm1=prm1, im=im, mat=mat, occ=occ, sky=sky, units=units, key=key, base=base, prep=prep,
                extra=extra, core=RE.unit_core(units, im, prm1))


def build_variant(C, name):
    from edge_pipeline import regions as RE
    p = prm_of(C["prm1"], name)
    return RE.build(C["units"], C["mat"], C["occ"], C["sky"], C["im"], p, False, C["key"], C["prep"], extra=C["extra"])


# ---------------------------------------------------------------- eval (Parts A, B, C)
def _eval_one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import labels as LB
    from edge_pipeline import region_eval as RV
    from edge_pipeline import regions as RE
    from edge_pipeline import split_trace as ST
    setname, stem, pairs, names, traced = job
    C = image_context(setname, stem)
    p3 = dataclasses.replace(C["prm1"], version="3.0", merge_rule="gaec", beta=4.0)
    outs = {"v1": (C["run"].regions, "v1"),
            "v3_b4": (RE.build(C["units"], C["mat"], C["occ"], C["sky"], C["im"], p3, False, C["key"], C["prep"]), "v3")}
    for nm in names:
        outs[nm] = (build_variant(C, nm), "v1")
    ang = LB.angle_classes(setname, stem, pairs)
    P = [dict(p, mcls=ang[p["t"]][1]) for p in pairs]
    units = C["units"]
    eu = {}
    for p in P:
        q = p["q"]
        ar, ac, br, bc = (int(round(float(q[k]))) for k in ("a_row", "a_col", "b_row", "b_col"))
        eu[p["t"]] = (RV.end_label(units, ar, ac, int(q["half_a"])), RV.end_label(units, br, bc, int(q["half_b"])))
    crossers = {}
    for p in P:
        ts, pr, pc, _, _ = ST.segment(p["q"], units.shape)
        lab = units[pr, pc]
        for k in np.flatnonzero(lab[1:] != lab[:-1]) + 1:
            crossers.setdefault((min(int(lab[k - 1]), int(lab[k])), max(int(lab[k - 1]), int(lab[k]))), set()).add(p["type"])
    recs = {p["t"]: dict(t=p["t"], type=p["type"], w4=p["w4"], cls=p["mcls"], cfg={}, traced=traced.get(p["t"])) for p in P}
    summ = {}
    for name, (o, mode) in outs.items():
        o_t = o
        if o.cannot_added is not None:
            rag = o.rag.copy()
            rag[:, 4] |= o.cannot_added.astype(rag.dtype)
            o_t = dataclasses.replace(o, rag=rag)
        cells = RV.pair_cells(o.s2, P)
        tr = ST.Tracer(o_t, units, C["mat"], C["im"], C["core"], C["prm1"], mode)
        fmr = ST.fm_regions(cells)
        for t, c in cells.items():
            recs[t]["cfg"][name] = dict(fm=c["fm"], isplit=c["isplit"])
        for p in P:
            if p["type"] == "i" and cells[p["t"]]["isplit"]:
                recs[p["t"]]["cfg"][name]["tcls"] = tr.classify(p, fmr)[0]
        sm = dict(regions=RV.region_summary(o.s2, C["prm1"].A_min_frac), hash=o.content_hash(),
                  area_frac_q=[float(x) for x in np.percentile(np.bincount(o.s2.ravel())[1:] / o.s2.size, [10, 25, 50, 75, 90, 99])],
                  v5=o.stats.get("v5"))
        if o.v4_info is not None:
            und = [dict(why=u["why"], types=sorted(crossers.get(tuple(u["e"]), set()))) for rp in o.v4_info["repairs"] for u in rp["undone"]]
            sm["v4"] = dict(counts=o.v4_info["counts"], undone=und)
        summ[name] = sm
    return dict(set=setname, stem=stem, recs=list(recs.values()), summ=summ)


def eval_tables(R, names):
    P = {}
    for nm in names:
        n = np.array([r["summ"][nm]["regions"]["n_regions"] for r in R], float)
        e = dict(false_merges=fm_rates(R, nm), classes=class_rates(R, nm),
                 regions=dict(n_median=float(np.median(n)), n_q10=float(np.percentile(n, 10)), n_q90=float(np.percentile(n, 90)),
                              area_frac_q_median=[float(np.median([r["summ"][nm]["area_frac_q"][j] for r in R])) for j in range(6)]),
                 restored={c: rate(R, lambda r, c=c: r["type"] == "i" and r.get("traced") == c, lambda r, nm=nm: not r["cfg"][nm]["isplit"]) for c in CLASSES})
        e["inherited"] = rate(R, lambda r: r["type"] == "i", lambda r, nm=nm: r["cfg"][nm]["isplit"] and r["cfg"][nm].get("tcls") in ("b1", "b2"))
        e["direct"] = rate(R, lambda r: r["type"] == "i", lambda r, nm=nm: r["cfg"][nm]["isplit"] and r["cfg"][nm].get("tcls") in ("a", "b3", "b4"))
        if nm != "v1":
            e["delta_vs_v1"] = {k: paired(R, sel, lambda r, key=key: r["cfg"]["v1"][key], lambda r, key=key, nm=nm: r["cfg"][nm][key])
                                for k, sel, key in (("false_merge", lambda r: r["type"] in ("m", "b"), "fm"), ("i_split", lambda r: r["type"] == "i", "isplit"),
                                                    ("m_lightness", lambda r: r["type"] == "m" and r["cls"] == "lightness", "fm"))}
        v5 = [r["summ"][nm].get("v5") or {} for r in R]
        if any("extra_keep" in x for x in v5):
            e["extra_keep"] = {k: int(sum(x["extra_keep"].get(k, 0) for x in v5)) for k in ("n_candidates", "n_added", "n_depth", "n_bound")}
        if "v4" in R[0]["summ"][nm]:
            und = [u for r in R for u in r["summ"][nm]["v4"]["undone"]]
            e["repairs"] = dict(counts={c: int(sum(r["summ"][nm]["v4"]["counts"].get(c, 0) for r in R)) for c in set().union(*[r["summ"][nm]["v4"]["counts"] for r in R])},
                                undone=len(und), crossed=sum(1 for u in und if u["types"]),
                                crossed_m=sum(1 for u in und if "m" in u["types"]), crossed_b=sum(1 for u in und if "b" in u["types"]),
                                crossed_i=sum(1 for u in und if "i" in u["types"]))
        P[nm] = e
    return P


def cmd_eval(a):
    T = labels()
    tr = json.loads(TRACE.read_text())
    traced = {R["stem"]: {r["t"]: r["cfg"]["v1"]["tcls"] for r in R["recs"] if r["type"] == "i" and r["cfg"]["v1"].get("tcls")} for R in tr}
    names = part_variants(a.part)
    res = pool(_eval_one, [(s, st, T[(s, st)], names, traced.get(st, {})) for s, st in SRC.jobs_42() + SRC.jobs_38()], a.workers)
    allnames = ["v1", "v3_b4"] + names
    S = dict(part=a.part, per_set={k: eval_tables(R, allnames) for k, R in sets_of(res).items()},
             per_image_hash={r["stem"]: {k: v["hash"] for k, v in r["summ"].items()} for r in res})
    if a.part == "B":
        P80 = eval_tables(res, allnames)
        rp = P80["B_repair"]["repairs"]
        red = P80["v1"]["inherited"]["w"]["value"] - P80["B_repair"]["inherited"]["w"]["value"]
        new = P80["B_repair"]["direct"]["w"]["value"] - P80["v1"]["direct"]["w"]["value"]
        S["criterion"] = dict(crossed_m=rp["crossed_m"], crossed_i=rp["crossed_i"], ratio_ok=bool(rp["crossed_m"] >= 2 * rp["crossed_i"] and rp["crossed_m"] > 0),
                              inherited_reduction_w=red, new_direct_w=new, splits_ok=bool(red > new))
        S["criterion"]["pass"] = S["criterion"]["ratio_ok"] and S["criterion"]["splits_ok"]
    d = OUT / f"eval_{a.part}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "records.json").write_text(json.dumps([{k: r[k] for k in ("set", "stem", "recs")} for r in res]))
    txt = json.dumps(S, indent=1, default=float)
    (d / "eval.json").write_text(txt)
    (d / "eval.md").write_text(render_eval(S, allnames, hashlib.sha256(txt.encode()).hexdigest()))
    print(json.dumps(S.get("criterion", "ok"), default=float))


def f3(d):
    return f"{d['value']:.3f} [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]"


def render_eval(S, names, sha):
    L = [f"# Phase 8e Part {S['part']}: region-level evaluation against v1 and v3 (β 4); descriptive", "", f"eval.json SHA-256 `{sha}`.",
         "Weighted rates [95% CI]. Shadow-pair (i) splits by Part T class (final state; added keep-splits count as cannot-links). "
         "Inherited = b1 + b2; direct = a + b3 + b4 (shares of all i weight).", ""]
    if "criterion" in S:
        c = S["criterion"]
        L += [f"**Keep criterion (all 80):** undone boundaries crossed by material (m) pairs {c['crossed_m']} vs shadow (i) pairs {c['crossed_i']} "
              f"(needs m ≥ 2 × i): {c['ratio_ok']}; inherited-split reduction {c['inherited_reduction_w']:.4f} vs new direct splits {c['new_direct_w']:.4f}: "
              f"{c['splits_ok']}. **{'PASS' if c['pass'] else 'FAIL: repair dropped'}**.", ""]
    for st, P in S["per_set"].items():
        L += [f"## The {st}", "", "| variant | false merge m+b | m lightness | m chromatic | b | i split | " + " | ".join(CLASSES)
              + " | inherited / direct | Δ false merge | Δ i split | Δ m lightness | regions / image |", "|" + "---|" * (12 + len(CLASSES))]
        for nm in names:
            e = P[nm]
            F, C = e["false_merges"], e["classes"]
            d = e.get("delta_vs_v1")
            L.append(f"| {nm} | {f3(F['false_merge']['w'])} | {F['m_lightness']['w']['value']:.3f} | {F['m_chromatic']['w']['value']:.3f} | {F['b']['w']['value']:.3f} | "
                     f"{f3(C['i_split']['w'])} | " + " | ".join(f"{C[c]['w']['value']:.3f}" for c in CLASSES)
                     + f" | {e['inherited']['w']['value']:.3f} / {e['direct']['w']['value']:.3f}"
                     + (f" | {f3(d['false_merge']['w'])} | {f3(d['i_split']['w'])} | {f3(d['m_lightness']['w'])}" if d else " | — | — | —")
                     + f" | {e['regions']['n_median']:.0f} |")
        L += ["", "Restored Phase 8b splits (weighted share of each class):", "", "| variant | " + " | ".join(CLASSES) + " |", "|" + "---|" * (1 + len(CLASSES))]
        for nm in names:
            r = P[nm]["restored"]
            L.append(f"| {nm} | " + " | ".join(f"{r[c]['w']['value']:.3f}" if r[c]['w']['n'] else "—" for c in CLASSES) + " |")
        L.append("")
        for nm in names:
            if "extra_keep" in P[nm]:
                L.append(f"- {nm}: added keep-splits {P[nm]['extra_keep']}")
            if "repairs" in P[nm]:
                r = P[nm]["repairs"]
                L.append(f"- {nm}: repairs {r['counts']}; undone {r['undone']}, crossed by an annotated pair {r['crossed']} (m {r['crossed_m']}, b {r['crossed_b']}, i {r['crossed_i']})")
        L.append("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- Part C
def _cfeat_one(job):
    import cv2
    cv2.setNumThreads(1)
    SRC.ie_path()
    import annotate_pairs as AP
    import common as C
    from edge_pipeline import adapters as AD
    from edge_pipeline import bundle_reader as BR
    from edge_pipeline import labels as LB
    from edge_pipeline import regions_v4 as R4
    from edge_pipeline import shadow_score as SS
    from edge_pipeline.provenance import LOCK
    setname, stem, pairs = job
    ev, _, _ = AD.load(setname, stem)
    img = C.load_rgb(AD.image_inputs(setname, stem)["image"])
    p, valid = C.log_rgb(img), C.valid_mask(img)
    isd = BR.read_bundle(V1B, stem, expect_env_hash=file_sha256(LOCK))["isd"].astype(np.float64)
    ctx = SS.Context(ev, R4.load_rho(stem))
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
        dark, bright = (ma, mb) if ma.mean() <= mb.mean() else (mb, ma)
        out.append(rec | dict(valid=True, f=SS.pair_features(ctx, pr, float((dark - bright) @ nbar), dark, nbar)))
    d = SCORE / "features"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{stem}.json").write_text(json.dumps(dict(set=setname, stem=stem, split=SRC.split_of(stem), pairs=out), default=float))
    return dict(set=setname, stem=stem, split=SRC.split_of(stem), pairs=out)


def cmd_ctrain(a):
    from edge_pipeline import shadow_score as SS
    T = labels()
    res = pool(_cfeat_one, [(s, st, T[(s, st)]) for s, st in SRC.jobs_42() + SRC.jobs_38()], a.workers)
    F = {r["stem"]: r for r in res}
    train = sorted(s for s, x in F.items() if x["split"] == "train")
    perm = np.random.default_rng(0).permutation(len(train))
    fold = {train[i]: int(np.flatnonzero(perm == i)[0]) % 5 for i in range(len(train))}
    tgt = lambda r: r["type"] == "m" and r["cls"] == "lightness"
    ctl = lambda r: r["type"] == "i"

    def xy(stems):
        R = [r for s in stems for r in F[s]["pairs"] if r.get("valid") and (tgt(r) or ctl(r))]
        return SS.raw_matrix([r["f"] for r in R]), np.array([1.0 if tgt(r) else 0.0 for r in R])

    models, scores = {}, {}
    for kind in ("lr", "gbt"):
        sc, fold_models = {}, []
        for k in range(5):
            m = SS.fit(kind, *xy([s for s in train if fold[s] != k]))
            fold_models.append(m)
            for s in train:
                if fold[s] == k:
                    rows = [r for r in F[s]["pairs"] if r.get("valid")]
                    if rows:
                        for r, z in zip(rows, SS.score(m, SS.raw_matrix([r["f"] for r in rows]))):
                            sc[(s, r["t"])] = float(z)
        full = SS.fit(kind, *xy(train))
        for s, x in F.items():
            if x["split"] == "val":
                rows = [r for r in x["pairs"] if r.get("valid")]
                if rows:
                    for r, z in zip(rows, SS.score(full, SS.raw_matrix([r["f"] for r in rows]))):
                        sc[(s, r["t"])] = float(z)
        ns = np.array([sc[(s, r["t"])] for s in train for r in F[s]["pairs"] if r.get("valid") and ctl(r)])
        thr = {f"{f:g}": float(np.quantile(ns, 1 - f)) for f in (0.01, 0.05, 0.1)}
        models[kind] = dict(kind=kind, folds=fold, fold_models=fold_models, full=full, thresholds=thr)
        scores[kind] = sc
    S = dict(per_split={}, importances={k: SS.importances(models[k]["full"]) for k in models}, thresholds={k: models[k]["thresholds"] for k in models})
    for split, stems in (("train_oof", train), ("val", sorted(s for s, x in F.items() if x["split"] == "val")),
                         ("42", sorted(s for s, x in F.items() if x["set"] != SRC.FRESH_SET)), ("38", sorted(s for s, x in F.items() if x["set"] == SRC.FRESH_SET))):
        E = {}
        for kind in models:
            sc = scores[kind]
            item = lambda sel: [(i, sc[(s, r["t"])]) for i, s in enumerate(stems) for r in F[s]["pairs"] if r.get("valid") and sel(r)]
            Pn, Nn = item(tgt), item(ctl)
            ps, ns = np.array([x[1] for x in Pn]), np.array([x[1] for x in Nn])
            E[kind] = dict(auc=_auc_ci(Pn, Nn, len(stems)),
                           recall={f"{f:g}": float((ps > np.quantile(ns, 1 - f)).mean()) for f in (0.01, 0.05, 0.1)},
                           recall_at_train_thresholds={k: float((ps > t).mean()) for k, t in models[kind]["thresholds"].items()},
                           fpr_at_train_thresholds={k: float((ns > t).mean()) for k, t in models[kind]["thresholds"].items()},
                           ref={g: CU.auc([x[1] for x in item(sel)], ns) for g, sel in (("m_chromatic", lambda r: r["type"] == "m" and r["cls"] == "chromatic"),
                                                                                      ("b", lambda r: r["type"] == "b"))})
        S["per_split"][split] = E
    pick = max(models, key=lambda k: (S["per_split"]["train_oof"][k]["auc"]["value"], k == "lr"))
    SCORE.mkdir(parents=True, exist_ok=True)
    for kind, m in models.items():
        (SCORE / f"model_{kind}.json").write_text(json.dumps(m))
    sel = dict(model=pick, rule="higher out-of-fold train AUC", oof_auc={k: S["per_split"]["train_oof"][k]["auc"]["value"] for k in models},
               model_sha256={k: file_sha256(SCORE / f"model_{k}.json") for k in models})
    (SCORE / "selection.json").write_text(json.dumps(sel, indent=1))
    S["selection"] = sel
    txt = json.dumps(S, indent=1, default=float)
    (SCORE / "score.json").write_text(txt)
    L = ["# Phase 8e Part C: combined shadow-vs-material score", "", f"score.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`.",
         "Targets lightness-like material (m) pairs (y = 1) vs shadow (i) pairs. AUC [95% image-bootstrap CI]; recall at shadow FPR 1 / 5 / 10%. "
         "train_oof = out-of-fold scores on the 60; val = the model fit on all 60; the 42 / the 38 mix both.", "",
         f"**Model for the keep-split rule: {pick}** ({sel['rule']}: {sel['oof_auc']}). Thresholds (OOF train, shadow FPR): {S['thresholds']}.", "",
         "| split | model | AUC | recall @1 / 5 / 10% | at the train thresholds 1 / 5%: recall (shadow FPR) | AUC chromatic m vs i, b vs i |", "|---|---|---|---|---|---|"]
    for split, E in S["per_split"].items():
        for kind, e in E.items():
            L.append(f"| {split} | {kind} | {f3(e['auc'])} | " + " / ".join(f"{e['recall'][f]:.3f}" for f in ("0.01", "0.05", "0.1"))
                     + f" | {e['recall_at_train_thresholds']['0.01']:.3f} ({e['fpr_at_train_thresholds']['0.01']:.3f}) / {e['recall_at_train_thresholds']['0.05']:.3f} "
                     f"({e['fpr_at_train_thresholds']['0.05']:.3f}) | {e['ref']['m_chromatic']:.3f}, {e['ref']['b']:.3f} |")
    L += ["", "Feature importances (full models; logistic |standardised weight|, trees gain share):", ""]
    for kind, imp in S["importances"].items():
        L.append(f"- {kind}: " + ", ".join(f"{k} {v:.3f}" for k, v in sorted(imp.items(), key=lambda kv: -kv[1])))
    (SCORE / "score.md").write_text("\n".join(L) + "\n")
    print(json.dumps(dict(selection=sel, auc={s: {k: round(v["auc"]["value"], 3) for k, v in E.items()} for s, E in S["per_split"].items()}), indent=1))


def _auc_ci(Pn, Nn, n_img):
    if not Pn or not Nn:
        return dict(value=float("nan"), ci95=[float("nan")] * 2, n_pos=len(Pn), n_neg=len(Nn))
    p, n = np.array(Pn), np.array(Nn)
    v = CU.auc(p[:, 1], n[:, 1])
    bs = []
    for row in HA.boot_index(n_img):
        c = np.bincount(row, minlength=n_img)
        wp, wn = c[p[:, 0].astype(int)], c[n[:, 0].astype(int)]
        if wp.sum() and wn.sum():
            bs.append(CU.auc(p[:, 1], n[:, 1], wp, wn))
    return dict(value=v, ci95=HA.ci(bs), n_pos=len(Pn), n_neg=len(Nn))


# ---------------------------------------------------------------- Part D
def _link_one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import labels as LB
    from edge_pipeline import region_eval as RV
    from edge_pipeline import regions_v5 as R5
    setname, stem, ibm = job
    C = image_context(setname, stem)
    ann, _ = LB.v11_file(stem)
    dp = []
    for p in ann["pairs"]:
        if p["type"] == "d" and d_kind(p):
            q = LB.q_from_v11(p, stem)
            dp.append(dict(t=q["t"], type=d_kind(p), q=q, w4=1.0))
    P = [dict(p) for p in ibm] + dp
    ang = LB.angle_classes(setname, stem, P)
    out = {}
    for base in LINK_BASES:
        o = C["run"].regions if base == "v1" else build_variant(C, base)
        recs = []
        for p in P:
            q = p["q"]
            ar, ac, br, bc = (int(round(float(q[k]))) for k in ("a_row", "a_col", "b_row", "b_col"))
            recs.append(dict(t=p["t"], type=p["type"], w4=float(p["w4"]), cls=ang[p["t"]][1],
                             ra=RV.end_label(o.s2, ar, ac, int(q["half_a"])), rb=RV.end_label(o.s2, br, bc, int(q["half_b"])), cfg={}))
        info = {}
        for dl, tc, m in LINK_GRID:
            nm = link_name(dl, tc, m)
            prm = dataclasses.replace(C["prm1"], link=True, link_delta=dl, link_tau_c=tc, link_method=m)
            rg, inf = R5.ratio_link(C["units"], o.s2, o.rag, C["im"], prm, C["base"], C["extra"]["rho"]["rho"])
            info[nm] = inf
            for r in recs:
                r["cfg"][nm] = bool(r["ra"] > 0 and r["rb"] > 0 and rg[r["ra"]] == rg[r["rb"]])
        out[base] = dict(recs=recs, info=info)
    return dict(set=setname, stem=stem, split=SRC.split_of(stem), bases=out)


def cmd_link(a):
    T = labels()
    res = pool(_link_one, [(s, st, T[(s, st)]) for s, st in SRC.jobs_42() + SRC.jobs_38()], a.workers)
    names = [link_name(*g) for g in LINK_GRID]
    S = dict(per_base={}, pick={})
    for base in LINK_BASES:
        tr = [dict(stem=r["stem"], recs=r["bases"][base]["recs"]) for r in res if r["split"] == "train"]
        va = [dict(stem=r["stem"], recs=r["bases"][base]["recs"]) for r in res if r["split"] == "val"]
        s42 = [dict(stem=r["stem"], recs=r["bases"][base]["recs"]) for r in res if r["set"] != SRC.FRESH_SET]
        s38 = [dict(stem=r["stem"], recs=r["bases"][base]["recs"]) for r in res if r["set"] == SRC.FRESH_SET]
        tab = {sp: {nm: link_metrics(R, nm) for nm in names} for sp, R in (("train", tr), ("val", va), ("42", s42), ("38", s38))}
        adm = [nm for nm in names if tab["train"][nm]["pooled_fl"]["value"] <= FL_MAX and tab["train"][nm]["dL_fl_count"] <= DL_MAX]
        order = {link_name(*g): g for g in LINK_GRID}
        adm.sort(key=lambda nm: (-tab["train"][nm]["recovery_w"]["value"], -tab["train"][nm]["dR_recall"]["value"], order[nm][0], order[nm][1],
                                 0 if order[nm][2] == "complete" else 1))
        S["per_base"][base] = dict(tables=tab, admissible=adm,
                                   groups={nm: {k: int(sum(r["bases"][base]["info"][nm].get(k, 0) for r in res)) for k in ("links_used", "links_skipped_guard", "n_multi_region_groups")} for nm in names})
        S["pick"][base] = adm[0] if adm else None
    d = OUT / "link"
    d.mkdir(parents=True, exist_ok=True)
    (d / "records.json").write_text(json.dumps([{k: r[k] for k in ("set", "stem", "split", "bases")} for r in res], default=float))
    txt = json.dumps(S, indent=1, default=float)
    (d / "link.json").write_text(txt)
    L = ["# Phase 8e Part D: ratio-gated linking", "", f"link.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`.",
         f"Selection per base (train): max weighted recovery of split shadow pairs, s.t. pooled false links on material ∪ distant different-material ≤ {FL_MAX} "
         f"and ≤ {DL_MAX} distant different-material false links; ties: distant same-material recall, smaller δ_link, smaller τ_c, complete.", ""]
    for base, B in S["per_base"].items():
        L += [f"## Base {base}: pick **{S['pick'][base]}** (admissible {len(B['admissible'])} / {len(names)})", ""]
        for sp in ("train", "val", "42", "38"):
            L += [f"### {sp}", "", "| config | recovery (w) | recovery lightness / chromatic | pooled FL | m FL (w) | m FL lightness / chromatic | d_L FL (count) | d_R recall | b FL |",
                  "|---|---|---|---|---|---|---|---|---|"]
            for nm in names:
                M = B["tables"][sp][nm]
                mark = " **(pick)**" if nm == S["pick"][base] else (" (adm.)" if nm in B["admissible"] else "")
                L.append(f"| {nm}{mark} | {f3(M['recovery_w'])} | {M['recovery_w_lightness']['value']:.3f} / {M['recovery_w_chromatic']['value']:.3f} | {f3(M['pooled_fl'])} | "
                         f"{f3(M['m_fl_w'])} | {M['m_fl_w_lightness']['value']:.3f} / {M['m_fl_w_chromatic']['value']:.3f} | {M['dL_fl']['value']:.3f} ({M['dL_fl_count']}) | "
                         f"{f3(M['dR_recall'])} | {M['b_fl_w']['value']:.3f} |")
            L.append("")
    (d / "link.md").write_text("\n".join(L) + "\n")
    print(json.dumps(S["pick"], indent=1))


# ---------------------------------------------------------------- configs and bundles
def make_configs(part):
    from edge_pipeline import config as CF
    d = CFG_DIR / part
    d.mkdir(parents=True, exist_ok=True)
    names = []
    for arm in ARMS:
        src = (SRC.ROOT / "configs" / f"{arm}_regions_v1.yaml").read_text().splitlines()
        k = 0
        while k < len(src) and src[k].startswith("#"):
            k += 1
        for v in part_variants(part):
            nm = f"{arm}_regions_v4_{v}"
            out = [f"# {nm}: {arm}_regions_v1 with Phase 8e variant {v} (parallel). Not adopted."]
            for ln in src[k:]:
                s = ln.strip()
                ind = ln[:len(ln) - len(ln.lstrip())]
                if s.startswith("name:"):
                    ln = f"name: {nm}"
                elif s.startswith("source: region_builder_v1"):
                    ln = f"{ind}source: region_builder_v4             # Phase 8e variant; a loss input only"
                elif s.startswith('version: "1.0"'):
                    ln = ln.replace('"1.0"', '"4.0"', 1)
                out.append(ln)
                if s.startswith("sat_threshold:"):
                    for key, val in variant_fields(v).items():
                        out.append(f"{ind}{key}: {json.dumps(val) if isinstance(val, str) else ('true' if val is True else 'false' if val is False else val)}")
            (d / f"{nm}.yaml").write_text("\n".join(out) + "\n")
            names.append(nm)
    hs = {nm: CF.config_hash(CF.load(d / f"{nm}.yaml")) for nm in names}
    assert len(set(hs.values())) == len(hs)
    return hs


def cmd_configs(a):
    for nm, h in make_configs(a.part).items():
        print(nm, h)


ALLOWED_META = {"content_hash", "groups", "region", "provenance", "created"}


def _bundle_one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import bundle_reader as BR
    from edge_pipeline import config as CF
    from edge_pipeline import pipeline as PL
    from edge_pipeline import writer as WR
    from edge_pipeline.provenance import LOCK
    part, cname, setname, stem, out_dir = job
    cfg = CF.load(CFG_DIR / part / f"{cname}.yaml")
    run = PL.run(cfg, setname, stem)
    b = WR.bundle_from_run(run, cfg, created=CREATED)
    b.write(out_dir)
    lock = file_sha256(LOCK)
    r = BR.read_bundle(out_dir, stem, expect_env_hash=lock)
    reg = r["region"]
    gref = reg["groups"] if "groups" in reg else reg["s2"]
    res = dict(config=cname, stem=stem, content_hash=b.content_hash(), reader_ok=r["content_hash"] == b.content_hash(),
               env_hash_is_lock=b.provenance["env"]["env_hash"] == lock, region_hash=b.region["meta"]["content_hash"],
               config_hash=b.provenance["config_hash"], groups_in_reader=bool(np.array_equal(gref, r["group_ids"])),
               groups_hash=hashlib.sha256(np.ascontiguousarray(r["group_ids"]).tobytes()).hexdigest())
    arm = next(x for x in ARMS if cname.startswith(x + "_regions_v4"))
    ref = SRC.OUT / "bundles" / f"{arm}_regions_v1"
    with np.load(Path(out_dir) / f"{stem}.npz") as z:
        na = {k: z[k] for k in z.files}
    with np.load(ref / f"{stem}.npz") as z:
        oa = {k: z[k] for k in z.files}
    nonreg = sorted(k for k in oa if k != "group_ids" and not k.startswith("region/"))
    same = sorted(k for k in na if k != "group_ids" and not k.startswith("region/")) == nonreg and all(
        na[k].dtype == oa[k].dtype and na[k].shape == oa[k].shape and na[k].tobytes() == oa[k].tobytes() for k in nonreg)
    nm = json.loads((Path(out_dir) / f"{stem}.json").read_text())
    om = json.loads((ref / f"{stem}.json").read_text())
    meta_ok = set(nm) == set(om) and all(nm[k] == om[k] for k in om if k not in ALLOWED_META)
    pn, po = dict(nm["provenance"]), dict(om["provenance"])
    cn, co = pn.pop("components"), po.pop("components")
    for k in ("config_name", "config_hash", "config"):
        pn.pop(k), po.pop(k)
    prov_ok = pn == po and {k: v for k, v in cn.items() if k != "regions.builder"} == {k: v for k, v in co.items() if k != "regions.builder"}
    res |= dict(nonregion_identical=bool(same), meta_ok=bool(meta_ok), prov_ok=bool(prov_ok))
    return res


def cmd_bundles(a):
    hs = make_configs(a.part)
    names = sorted(hs)
    E = json.loads(((OUT / f"eval_{a.part}") / "eval.json").read_text())["per_image_hash"] if a.part != "D" else None
    jobs80 = SRC.jobs_42() + SRC.jobs_38()
    r1 = pool(_bundle_one, [(a.part, n, s, t, str(OUT / "bundles" / a.part / n)) for n in names for s, t in jobs80], a.workers)
    if a.part == "D":            # determinism: recompute the D region outputs in an independent pool (no second bundle set)
        rec = pool(_dregion_hash, [(s, t) for s, t in jobs80], a.workers)
        E = {r["stem"]: r["hashes"] for r in rec}
    keys = ("reader_ok", "env_hash_is_lock", "groups_in_reader", "nonregion_identical", "meta_ok", "prov_ok")
    S = {}
    for n in names:
        x = [r for r in r1 if r["config"] == n]
        v = n.split("_regions_v4_")[1]
        S[n] = dict(n=len(x), **{k: sum(r[k] for r in x) for k in keys}, region_hash_recomputed_equal=sum(r["region_hash"] == E[r["stem"]][v] for r in x),
                    config_hash=hs[n], sha256_sorted_content_hashes=hashlib.sha256("\n".join(sorted(f"{r['stem']}:{r['content_hash']}" for r in x)).encode()).hexdigest())
    by = {}
    for r in r1:
        by.setdefault((r["config"].split("_regions_v4_")[1], r["stem"]), set()).add((r["region_hash"], r["groups_hash"]))
    S["regions_groups_same_across_arms"] = sum(len(v) == 1 for v in by.values())
    S["n_variant_image"] = len(by)
    S["pass"] = all(S[n][k] == 80 for n in names for k in keys + ("region_hash_recomputed_equal",)) and S["regions_groups_same_across_arms"] == len(by)
    (OUT / f"bundles_{a.part}.json").write_text(json.dumps(dict(summary=S, run1=r1), indent=1))
    print(json.dumps(dict(part=a.part, pass_=S["pass"], same=S["regions_groups_same_across_arms"], n=len(by)), indent=1))


def _dregion_hash(job):
    import cv2
    cv2.setNumThreads(1)
    setname, stem = job
    C = image_context(setname, stem)
    return dict(stem=stem, hashes={v: build_variant(C, v).content_hash() for v in part_variants("D")})


# ---------------------------------------------------------------- Part E
def _sun_one(job):
    import cv2
    cv2.setNumThreads(1)
    SRC.ie_path()
    import common as C
    from edge_pipeline import adapters as AD
    from edge_pipeline import bundle_reader as BR
    from edge_pipeline import sun as SU
    from edge_pipeline.provenance import LOCK
    setname, stem = job
    paths = AD.image_inputs(setname, stem)
    g = np.load(paths["geom"])
    nh, nv, D, sky = g["n_hat"].astype(np.float64), g["normal_valid"].astype(bool), g["D"].astype(np.float64), g["sky_mask"].astype(bool)
    h, w = nv.shape
    img = C.load_rgb(paths["image"])
    H, W = img.shape[:2]
    small = cv2.resize(img.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    valid_s = np.all((small > 0) & (small < 65000), -1)
    b = BR.read_bundle(V1B, stem, expect_env_hash=file_sha256(LOCK))
    isd, s2 = b["isd"].astype(np.float64), b["region"]["s2"]
    vfull = C.valid_mask(img)
    n_med = np.median(isd[vfull], axis=0)
    n_med /= np.linalg.norm(n_med)
    y = np.log(np.maximum(small.astype(np.float64), 1.0)) @ n_med
    s2n = s2[(np.arange(h) * H // h)][:, (np.arange(w) * W // w)]
    area = np.bincount(s2.ravel())
    big = area >= SU.MIN_REGION_FRAC * s2.size
    ok = nv & ~sky & valid_s & big[s2n]
    idx = np.flatnonzero(ok.ravel())
    if len(idx) > SU.MAX_PX:
        idx = idx[np.linspace(0, len(idx) - 1, SU.MAX_PX).astype(int)]
    res = dict(set=setname, stem=stem, n_px=int(len(idx)), n_big_regions=int(big[1:].sum()))
    if len(idx) < SU.MIN_PX or not big[1:].any():
        return res | dict(fit_ok=False, reason="too few pixels")
    nrm = nh.reshape(-1, 3)[idx]
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    fit = SU.fit_sun(y.ravel()[idx], nrm, s2n.ravel()[idx])
    res |= dict(fit=fit, fit_ok=bool(fit["r2_gain"] >= SU.MIN_R2_GAIN))
    if not res["fit_ok"]:
        return res | dict(reason="r2_gain below threshold")
    f, cx, cy, src = SU.intrinsics(paths["geom"], (h, w))
    mask = SU.shadow_mask(D, sky, fit["s"], f, cx, cy)
    res |= dict(intrinsics=src, shadow_frac=float(mask.mean()))
    up = mask[(np.arange(H) * h // H)][:, (np.arange(W) * w // W)]
    np.savez_compressed(OUT / "sun" / f"{stem}.npz", mask=mask)
    res["mask"] = up
    return res


def _sun_pairs(job):
    from edge_pipeline import labels as LB
    r, pairs = job
    setname, stem = r["set"], r["stem"]
    ang = LB.angle_classes(setname, stem, pairs)
    up = r.pop("mask", None)
    out = []
    for p in pairs:
        q = p["q"]
        rec = dict(t=p["t"], type=p["type"], cls=ang[p["t"]][1])
        if up is not None:
            fr = []
            for rr, cc, hh in ((q["a_row"], q["a_col"], q["half_a"]), (q["b_row"], q["b_col"], q["half_b"])):
                rr, cc, hh = int(round(float(rr))), int(round(float(cc))), int(hh)
                fr.append(float(up[max(rr - hh, 0):rr + hh + 1, max(cc - hh, 0):cc + hh + 1].mean()))
            rec["score"] = abs(fr[0] - fr[1])
        out.append(rec)
    return dict(r, pairs=out)


def cmd_sun(a):
    (OUT / "sun").mkdir(parents=True, exist_ok=True)
    jobs = SRC.jobs_42() + SRC.jobs_38()
    fits = pool(_sun_one, jobs, a.workers)
    n_fail = sum(not r["fit_ok"] for r in fits)
    S = dict(n_images=len(fits), n_fit_failed=n_fail, per_image={r["stem"]: {k: v for k, v in r.items() if k not in ("mask",)} for r in fits})
    if n_fail > len(fits) / 2:
        S["verdict"] = "no-go: the sun fit failed on more than half the images (early stop)"
    else:
        T = labels()
        res = [_sun_pairs((r, T[(r["set"], r["stem"])])) for r in fits]
        S["per_set"] = {}
        for k, R in sets_of(res).items():
            stems = [r["stem"] for r in R]
            item = lambda sel: [(i, p["score"]) for i, r in enumerate(R) for p in r["pairs"] if sel(p) and "score" in p]
            Pn = item(lambda p: p["type"] == "i")
            Nn = item(lambda p: p["type"] == "m" and p["cls"] == "lightness")
            nT = sum(1 for r in R for p in r["pairs"] if p["type"] == "i")
            nN = sum(1 for r in R for p in r["pairs"] if p["type"] == "m" and p["cls"] == "lightness")
            S["per_set"][k] = dict(auc=_auc_ci(Pn, Nn, len(stems)), coverage_shadow_pairs=len(Pn) / max(nT, 1), coverage_lightness_m=len(Nn) / max(nN, 1),
                                   n_fit_failed=sum(1 for r in R if not r["fit_ok"]), n_images=len(R))
        go = all(v["auc"]["value"] >= 0.75 for v in S["per_set"].values())
        S["verdict"] = "go" if go else "no-go: AUC below 0.75 on at least one set"
    txt = json.dumps(S, indent=1, default=float)
    (OUT / "sun.json").write_text(txt)
    r2 = [r["fit"]["r2_gain"] for r in fits if "fit" in r]
    L = ["# Phase 8e Part E: sun-direction feasibility", "", f"sun.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`.", "",
         f"**Verdict: {S['verdict']}.** Sun fit failed on {n_fail} / {len(fits)} images (R²_gain < 0.05 or too few pixels). "
         f"R²_gain over fitted images: median {np.median(r2) if r2 else float('nan'):.3f}, q10 {np.percentile(r2, 10) if r2 else float('nan'):.3f}, "
         f"q90 {np.percentile(r2, 90) if r2 else float('nan'):.3f}.", ""]
    for k, v in S.get("per_set", {}).items():
        L.append(f"- The {k}: AUC (shadow pairs crossing the predicted shadow boundary more than lightness-like material pairs) {f3(v['auc'])}; "
                 f"coverage shadow pairs {v['coverage_shadow_pairs']:.3f}, lightness-like m {v['coverage_lightness_m']:.3f}; fits failed {v['n_fit_failed']} / {v['n_images']}.")
    (OUT / "sun.md").write_text("\n".join(L) + "\n")
    print(S["verdict"], n_fail)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("eval", "configs", "bundles"):
        p = sub.add_parser(n)
        p.add_argument("--part", required=True, choices=["A", "B", "C", "D"])
        p.add_argument("--workers", type=int, default=24)
    for n in ("ctrain", "link", "sun"):
        p = sub.add_parser(n)
        p.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    dict(eval=cmd_eval, configs=cmd_configs, bundles=cmd_bundles, ctrain=cmd_ctrain, link=cmd_link, sun=cmd_sun)[a.cmd](a)


if __name__ == "__main__":
    main()
