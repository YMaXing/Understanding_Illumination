#!/usr/bin/env python3
"""Phase 8f (parallel; CPU only; train + val only; working arm illum_only). Definitions: METRICS.md "Phase 8f (parallel)".
Outputs under outputs/phase8f/.

    edge_pipeline/run_cpu.sh tools/phase8f.py train   [--workers 24]   # Part A: score v1 vs v2, choice, thresholds
    edge_pipeline/run_cpu.sh tools/phase8f.py cscores [--workers 24]   # label-free per-contour scores (chosen score)
    edge_pipeline/run_cpu.sh tools/phase8f.py evalB   [--workers 24]   # Part B: weight level vs illum_only
    edge_pipeline/run_cpu.sh tools/phase8f.py evalC   [--workers 24]   # Part C: region level vs v1, v3 beta 4, 8e hard rule
    edge_pipeline/run_cpu.sh tools/phase8f.py bundles --part B|C [--workers 20]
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
import phase8e as P8E  # noqa: E402
from phase8b_regions import labels, pool, sets_of  # noqa: E402
from edge_pipeline import cues as CU  # noqa: E402
from edge_pipeline import harness as HA  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import file_sha256  # noqa: E402

OUT = SRC.OUT / "phase8f"
MODELS = OUT / "score"
CS = OUT / "cscores"
V1B = SRC.OUT / "bundles"
BASE = "illum_only_regions_v1"
CFG_DIR = SRC.ROOT / "configs" / "phase8f"
FPRS = (0.01, 0.05, 0.1)
C_GRID = list(product((2.0, 4.0), (0.25, 0.5, 1.0)))
CREATED = "2026-11-28T00:00:00"


def tgt(r):
    return r["type"] == "m" and r["cls"] == "lightness"


def ctl(r):
    return r["type"] == "i"


# ---------------------------------------------------------------- Part A
def _feat_one(job):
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
    isd = BR.read_bundle(V1B / "working_default_regions_v1", stem, expect_env_hash=file_sha256(LOCK))["isd"].astype(np.float64)
    rho = R4.load_rho(stem)
    ctx = SS.Context(ev, rho)
    v2 = SS.ContourV2(ev, rho, ctx)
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
        out.append(rec | dict(valid=True, f=SS.pair_features_v2(ctx, v2, pr, float((dark - bright) @ nbar), dark, nbar)))
    d = MODELS / "features"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{stem}.json").write_text(json.dumps(dict(set=setname, stem=stem, split=SRC.split_of(stem), pairs=out), default=float))
    return dict(set=setname, stem=stem, split=SRC.split_of(stem), pairs=out)


def folds_of(F):
    train = sorted(s for s, x in F.items() if x["split"] == "train")
    perm = np.random.default_rng(0).permutation(len(train))
    return train, {train[i]: int(np.flatnonzero(perm == i)[0]) % 5 for i in range(len(train))}


def cv(F, kind, names):
    from edge_pipeline import shadow_score as SS
    train, fold = folds_of(F)

    def xy(stems):
        R = [r for s in stems for r in F[s]["pairs"] if r.get("valid") and (tgt(r) or ctl(r))]
        return SS.raw_matrix([r["f"] for r in R], names), np.array([1.0 if tgt(r) else 0.0 for r in R])

    sc, fms = {}, []
    for k in range(5):
        m = SS.fit(kind, *xy([s for s in train if fold[s] != k]), names)
        fms.append(m)
        for s in train:
            if fold[s] == k:
                rows = [r for r in F[s]["pairs"] if r.get("valid")]
                for r, z in zip(rows, SS.score(m, SS.raw_matrix([r["f"] for r in rows], names)) if rows else []):
                    sc[(s, r["t"])] = float(z)
    full = SS.fit(kind, *xy(train), names)
    for s, x in F.items():
        if x["split"] == "val":
            rows = [r for r in x["pairs"] if r.get("valid")]
            for r, z in zip(rows, SS.score(full, SS.raw_matrix([r["f"] for r in rows], names)) if rows else []):
                sc[(s, r["t"])] = float(z)
    ns = np.array([sc[(s, r["t"])] for s in train for r in F[s]["pairs"] if r.get("valid") and ctl(r)])
    thr = {f"{f:g}": float(np.quantile(ns, 1 - f)) for f in FPRS}
    return dict(kind=kind, names=list(names), folds=fold, fold_models=fms, full=full, thresholds=thr), sc


def report(F, sc, stems, thr):
    item = lambda sel: [(i, sc[(s, r["t"])]) for i, s in enumerate(stems) for r in F[s]["pairs"] if r.get("valid") and sel(r)]
    Pn, Nn = item(tgt), item(ctl)
    ps, ns = np.array([x[1] for x in Pn]), np.array([x[1] for x in Nn])
    return dict(auc=P8E._auc_ci(Pn, Nn, len(stems)), recall={f"{f:g}": float((ps > np.quantile(ns, 1 - f)).mean()) for f in FPRS},
                recall_at_train_thresholds={k: float((ps >= t).mean()) for k, t in thr.items()},
                fpr_at_train_thresholds={k: float((ns >= t).mean()) for k, t in thr.items()},
                ref={g: CU.auc([x[1] for x in item(sel)], ns) for g, sel in (("m_chromatic", lambda r: r["type"] == "m" and r["cls"] == "chromatic"),
                                                                           ("b", lambda r: r["type"] == "b"))})


def cmd_train(a):
    from edge_pipeline import shadow_score as SS
    T = labels()
    res = pool(_feat_one, [(s, st, T[(s, st)]) for s, st in SRC.jobs_42() + SRC.jobs_38()], a.workers)
    F = {r["stem"]: r for r in res}
    train, _ = folds_of(F)
    splits = dict(train_oof=train, val=sorted(s for s, x in F.items() if x["split"] == "val"),
                  **{"42": sorted(s for s, x in F.items() if x["set"] != SRC.FRESH_SET), "38": sorted(s for s, x in F.items() if x["set"] == SRC.FRESH_SET)})
    S = dict(per_split={}, importances={}, thresholds={})
    models = {}
    for ver, names in (("v1", SS.FEATURES), ("v2", SS.FEATURES_V2)):
        for kind in ("lr", "gbt"):
            m, sc = cv(F, kind, names)
            models[(ver, kind)] = (m, sc)
            S["importances"][f"{ver}_{kind}"] = SS.importances(m["full"])
            S["thresholds"][f"{ver}_{kind}"] = m["thresholds"]
            for sp, stems in splits.items():
                S["per_split"].setdefault(sp, {})[f"{ver}_{kind}"] = report(F, sc, stems, m["thresholds"])
    a1 = S["per_split"]["train_oof"]["v1_gbt"]["auc"]["value"]
    a2 = S["per_split"]["train_oof"]["v2_gbt"]["auc"]["value"]
    chosen = "v2" if a2 >= a1 + 0.01 else "v1"
    S["choice"] = dict(chosen=chosen, rule="v2 if its trees out-of-fold train AUC is ≥ v1's + 0.01", v1_gbt_oof=a1, v2_gbt_oof=a2)
    MODELS.mkdir(parents=True, exist_ok=True)
    for (ver, kind), (m, _) in models.items():
        (MODELS / f"model_{ver}_{kind}.json").write_text(json.dumps(m))
    (MODELS / "choice.json").write_text(json.dumps(dict(S["choice"], model_file=f"model_{chosen}_gbt.json",
                                                        model_sha256=file_sha256(MODELS / f"model_{chosen}_gbt.json"),
                                                        thresholds=models[(chosen, "gbt")][0]["thresholds"]), indent=1))
    txt = json.dumps(S, indent=1, default=float)
    (MODELS / "score.json").write_text(txt)
    L = ["# Phase 8f Part A: score v2 vs v1", "", f"score.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`.",
         f"**Chosen: {chosen}** ({S['choice']['rule']}: trees out-of-fold train AUC v1 {a1:.4f}, v2 {a2:.4f}).", "",
         "Lightness-like material pairs vs shadow pairs. AUC [95% image-bootstrap CI]; recall at shadow FPR 1 / 5 / 10%; AUC of chromatic material pairs "
         "and boundary pairs against shadow pairs; at the out-of-fold train thresholds: recall (shadow FPR).", "",
         "| split | score | AUC | recall @1 / 5 / 10% | at the train thresholds 1 / 5 / 10%: recall (shadow FPR) | chromatic m, b vs shadows |", "|---|---|---|---|---|---|"]
    for sp, E in S["per_split"].items():
        for k, e in E.items():
            L.append(f"| {sp} | {k} | {e['auc']['value']:.3f} [{e['auc']['ci95'][0]:.3f}, {e['auc']['ci95'][1]:.3f}] | "
                     + " / ".join(f"{e['recall'][f'{f:g}']:.3f}" for f in FPRS) + " | "
                     + " / ".join(f"{e['recall_at_train_thresholds'][f'{f:g}']:.3f} ({e['fpr_at_train_thresholds'][f'{f:g}']:.3f})" for f in FPRS)
                     + f" | {e['ref']['m_chromatic']:.3f}, {e['ref']['b']:.3f} |")
    L += ["", "Feature importances (full models):", ""]
    for k, imp in S["importances"].items():
        L.append(f"- {k}: " + ", ".join(f"{n} {v:.3f}" for n, v in sorted(imp.items(), key=lambda kv: -kv[1])))
    (MODELS / "score.md").write_text("\n".join(L) + "\n")
    print(json.dumps(S["choice"], indent=1))


# ---------------------------------------------------------------- contour scores (label-free)
def _cs_one(job):
    import cv2
    cv2.setNumThreads(1)
    SRC.ie_path()
    import annotate_pairs as AP
    import common as C
    from edge_pipeline import adapters as AD
    from edge_pipeline import bundle_reader as BR
    from edge_pipeline import regions_v4 as R4
    from edge_pipeline import shadow_score as SS
    from edge_pipeline.provenance import LOCK
    setname, stem = job
    ch = json.loads((MODELS / "choice.json").read_text())
    M = json.loads((MODELS / ch["model_file"]).read_text())
    m = M["fold_models"][M["folds"][stem]] if stem in M["folds"] else M["full"]
    ev, _, _ = AD.load(setname, stem)
    img = C.load_rgb(AD.image_inputs(setname, stem)["image"])
    p, valid = C.log_rgb(img), C.valid_mask(img)
    isd = BR.read_bundle(V1B / "working_default_regions_v1", stem, expect_env_hash=file_sha256(LOCK))["isd"].astype(np.float64)
    rho = R4.load_rho(stem)
    ctx = SS.Context(ev, rho)
    v2 = SS.ContourV2(ev, rho, ctx) if ch["chosen"] == "v2" else None
    P = rho["pts"]
    bad = np.zeros(valid.shape, bool)
    H, W = valid.shape
    pl = {}
    for r0, c0, s, cid, dr, dc in zip(P["pr"], P["pc"], P["depth"], P["contour"], P["dark_r"], P["dark_c"]):
        if not s < 0:
            continue
        br, bc = int(np.clip(2 * r0 - dr, 0, H - 1)), int(np.clip(2 * c0 - dc, 0, W - 1))
        md, nd = AP.patch_stats(p, valid, bad, int(dr), int(dc), CU.Q_HALF)[0], AP.patch_stats(isd, valid, bad, int(dr), int(dc), CU.Q_HALF)[0]
        nbr_ = AP.patch_stats(isd, valid, bad, br, bc, CU.Q_HALF)[0]
        if not all(np.all(np.isfinite(x)) for x in (md, nd, nbr_)):
            continue
        nb = nd / np.linalg.norm(nd) + nbr_ / np.linalg.norm(nbr_)
        pl.setdefault(int(cid), []).append((md, nb / np.linalg.norm(nb), float(s)))
    feats = SS.contour_features(ctx, v2, pl)
    ids = np.array(sorted(feats), int)
    names = tuple(M.get("names", SS.FEATURES))
    logit = SS.score(m, SS.raw_matrix([feats[i] for i in ids], names)) if len(ids) else np.zeros(0)
    CS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CS / f"{stem}.npz", ids=ids, logit=logit.astype(np.float64))
    info = dict(stem=stem, version=ch["chosen"], fold=M["folds"].get(stem, "full"), n_contours=int(len(ids)),
                model_sha256=ch["model_sha256"], npz_sha256=file_sha256(CS / f"{stem}.npz"))
    (CS / f"{stem}.json").write_text(json.dumps(info, indent=1))
    return info


def cmd_cscores(a):
    res = pool(_cs_one, SRC.jobs_42() + SRC.jobs_38(), a.workers)
    ch = json.loads((MODELS / "choice.json").read_text())
    (CS / "thresholds.json").write_text(json.dumps(dict(version=ch["chosen"], model_file=ch["model_file"], model_sha256=ch["model_sha256"],
                                                        thresholds=ch["thresholds"], npz_sha256={r["stem"]: r["npz_sha256"] for r in sorted(res, key=lambda r: r["stem"])}),
                                                   indent=1))
    print(json.dumps(dict(n=len(res), contours=int(sum(r["n_contours"] for r in res)), thresholds_sha256=file_sha256(CS / "thresholds.json")), indent=1))


# ---------------------------------------------------------------- configs
def cfg_b(fpr):
    return f"{BASE}_scorerelax_fpr{fpr:g}"


def cfg_c(beta, gamma):
    return f"illum_only_regions_v3_soft_b{beta:g}_g{gamma:g}"


def make_configs(part):
    from edge_pipeline import config as CF
    d = CFG_DIR / part
    d.mkdir(parents=True, exist_ok=True)
    src = (SRC.ROOT / "configs" / f"{BASE}.yaml").read_text().splitlines()
    k = 0
    while k < len(src) and src[k].startswith("#"):
        k += 1
    names = []
    if part == "B":
        sha = file_sha256(CS / "thresholds.json")
        for f in FPRS:
            nm = cfg_b(f)
            out = [f"# {nm}: {BASE} plus the score in the relax rule (Phase 8f Part B, parallel; shadow FPR {f:g}). Regions v1 unchanged. Not adopted."]
            for ln in src[k:]:
                if ln.strip().startswith("name:"):
                    ln = f"name: {nm}"
                if ln.startswith("# reserved slots"):
                    out += ["  - name: score_lightness       # Phase 8f Part B: contours scored at or above t stop relaxing",
                            "    enabled: true", "    params:", f"      fpr: {f}", f"      cache_sha256: \"{sha}\"", ""]
                out.append(ln)
            (d / f"{nm}.yaml").write_text("\n".join(out) + "\n")
            names.append(nm)
    else:
        sha = file_sha256(CS / "thresholds.json")
        for beta, gamma in C_GRID:
            nm = cfg_c(beta, gamma)
            v3 = (SRC.ROOT / "configs" / "phase8b" / f"illum_only_regions_v3_b{beta:g}.yaml").read_text().splitlines()
            j = 0
            while j < len(v3) and v3[j].startswith("#"):
                j += 1
            out = [f"# {nm}: illum_only_regions_v3_b{beta:g} with the score as a soft cost in the cost-based merger (Phase 8f Part C, parallel;",
                   f"# c = A − beta·R − gamma·ℓ_s·logit, gamma {gamma:g}). Not adopted."]
            for ln in v3[j:]:
                s_ = ln.strip()
                ind = ln[:len(ln) - len(ln.lstrip())]
                if s_.startswith("name:"):
                    ln = f"name: {nm}"
                out.append(ln)
                if s_.startswith("beta:"):
                    out += [f"{ind}score_gamma: {gamma}", f"{ind}score_cache_sha256: \"{sha}\""]
            (d / f"{nm}.yaml").write_text("\n".join(out) + "\n")
            names.append(nm)
    hs = {nm: CF.config_hash(CF.load(d / f"{nm}.yaml")) for nm in names}
    assert len(set(hs.values())) == len(hs)
    return hs


# ---------------------------------------------------------------- Part B (weight level)
def _b_one(job):
    import cv2
    cv2.setNumThreads(1)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import phase6_ab as P6
    from edge_pipeline import bundle as BU
    from edge_pipeline import config as CF
    from edge_pipeline import labels as LB
    from edge_pipeline import pipeline as PL
    from edge_pipeline.hashing import array_sha256
    setname, stem, pairs, names = job
    ang = LB.angle_classes(setname, stem, pairs)
    cls = {p["t"]: ang[p["t"]][1] for p in pairs if p["type"] == "m"}
    b = BU.read(V1B / BASE, stem)
    a1 = HA.illum_node_set(b)
    arms = {"base": (b.w, None)}
    for nm in names:
        run = PL.run(CF.load(CFG_DIR / "B" / f"{nm}.yaml"), setname, stem)
        n_raised = sum(len(d.idx) for d in run.deltas if d.tag == "lightness_edge")
        arms[nm] = (run.out.w, dict(w_sha256=array_sha256(run.out.w), region_hash=run.regions.content_hash(), n_raised=int(n_raised),
                                    n_off=int((a1 & ~run.out.relaxed).sum()), n_new=int((run.out.relaxed & ~a1).sum()),
                                    w_ge_base=bool((run.out.w >= b.w).all()),
                                    regions_equal=run.regions.content_hash() == b.region["meta"]["content_hash"]))
    out = dict(set=setname, stem=stem, arms={})
    for nm, (w, info) in arms.items():      # the contour rule uses the base's illumination node set for every arm (as in Phase 6)
        out["arms"][nm] = dict(merged=P6.decorate(HA.combined_cells(w, pairs), cls),
                               contour=P6.decorate(HA.combined_cells(w, pairs, long_rule=HA.contour_long_on(w < 0.5, a1)), cls), info=info)
    return out


def cmd_evalB(a):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import phase6_ab as P6
    make_configs("B")
    T = labels()
    names = [cfg_b(f) for f in FPRS]
    res = pool(_b_one, [(s, st, T[(s, st)], names) for s, st in SRC.jobs_42() + SRC.jobs_38()], a.workers)
    forms = P6.forms()
    S = dict(per_set={}, info={})
    for k, R in sets_of(res).items():
        idx = HA.boot_index(len(R))
        E = {}
        for rule in ("merged", "contour"):
            Pb = HA.per_image([r["arms"]["base"][rule] for r in R], forms)
            E[rule] = dict(base=HA.rate_table(Pb, idx))
            for nm in names:
                Pn = HA.per_image([r["arms"][nm][rule] for r in R], forms)
                E[rule][nm] = dict(rates=HA.rate_table(Pn, idx), delta=HA.delta_table(Pn, Pb, idx))
        S["per_set"][k] = E
        S["info"][k] = {nm: dict(n_raised=int(sum(r["arms"][nm]["info"]["n_raised"] for r in R)), n_off=int(sum(r["arms"][nm]["info"]["n_off"] for r in R)),
                                 n_new=int(sum(r["arms"][nm]["info"]["n_new"] for r in R)), images_changed=int(sum(r["arms"][nm]["info"]["n_off"] > 0 for r in R)), regions_equal=int(sum(r["arms"][nm]["info"]["regions_equal"] for r in R)),
                                 w_ge_base=int(sum(r["arms"][nm]["info"]["w_ge_base"] for r in R))) for nm in names}
    S["per_image_w_sha256"] = {r["stem"]: {nm: r["arms"][nm]["info"]["w_sha256"] for nm in names} for r in res}
    S["per_image_region_hash"] = {r["stem"]: {nm: r["arms"][nm]["info"]["region_hash"] for nm in names} for r in res}
    d = OUT / "evalB"
    d.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(S, indent=1, default=float)
    (d / "evalB.json").write_text(txt)
    L = ["# Phase 8f Part B: the score in the relax rule (weight level; regions v1 unchanged)", "", f"evalB.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`.",
         "Against illum_only without the resolver. Combined metric; merged-band rule (primary) and contour rule. Δ = variant − base [paired 95% CI].", ""]
    rows = (("recall_pf", "recall (pass/fail)"), ("conf_long_pf", "confusion (pass/fail)"), ("recall_cont", "recall (continuous)"),
            ("conf_long_cont", "confusion (continuous)"), ("conf_long_pf_within_lightness", "confusion on lightness-like m (pass/fail)"),
            ("conf_long_pf_within_chromatic", "confusion on chromatic m (pass/fail)"))
    for k, E in S["per_set"].items():
        L += [f"## The {k}", "", f"Illumination node pixels no longer relaxing: " + ", ".join(f"{nm.split('_')[-1]} {S['info'][k][nm]['n_off']}" for nm in names)
              + f"; regions equal to v1: " + ", ".join(f"{S['info'][k][nm]['regions_equal']}" for nm in names) + ".", ""]
        for rule in ("merged", "contour"):
            L += [f"### {rule} rule", "", "| quantity | base (w / unw) | " + " | ".join(f"{nm.split('_')[-1]}: Δ weighted [CI] (Δ unw)" for nm in names) + " |",
                  "|" + "---|" * (2 + len(names))]
            for key, lab in rows:
                bt = E[rule]["base"][key]
                L.append(f"| {lab} | {bt['w']['value']:.3f} / {bt['u']['value']:.3f} | " + " | ".join(
                    f"{E[rule][nm]['delta'][key]['w']['value']:+.4f} [{E[rule][nm]['delta'][key]['w']['ci95'][0]:+.4f}, {E[rule][nm]['delta'][key]['w']['ci95'][1]:+.4f}] "
                    f"({E[rule][nm]['delta'][key]['u']['value']:+.4f})" for nm in names) + " |")
            L.append("")
    (d / "evalB.md").write_text("\n".join(L) + "\n")
    print(json.dumps(S["info"], indent=1))


# ---------------------------------------------------------------- Part C (region level)
def c_fields(name):
    if name.startswith("v3_b"):                       # supplementary γ = 0 reference
        return dict(merge_rule="gaec", beta=float(name[4:]))
    if name == "e8_hard_fpr0.05":
        return dict(extra_keep="score", score_model="gbt", score_fpr=0.05)
    _, b, g = name.split("_")
    return dict(merge_rule="gaec", beta=float(b[1:]), score_gamma=float(g[1:]), score_cache_sha256=file_sha256(CS / "thresholds.json"))


def c_names():
    return [f"soft_b{b:g}_g{g:g}" for b, g in C_GRID]


def _c_one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import labels as LB
    from edge_pipeline import region_eval as RV
    from edge_pipeline import regions as RE
    from edge_pipeline import split_trace as ST
    setname, stem, pairs, names, traced = job
    C = P8E.image_context(setname, stem)
    p3 = dataclasses.replace(C["prm1"], version="3.0", merge_rule="gaec", beta=4.0)
    outs = {"v1": (C["run"].regions, "v1"), "v3_b4": (RE.build(C["units"], C["mat"], C["occ"], C["sky"], C["im"], p3, False, C["key"], C["prep"]), "v3")}
    for nm in names:
        p = dataclasses.replace(C["prm1"], version="4.0" if nm.startswith("e8") else "3.0", **c_fields(nm))
        outs[nm] = (RE.build(C["units"], C["mat"], C["occ"], C["sky"], C["im"], p, False, C["key"], C["prep"], extra=C["extra"]),
                    "v1" if nm.startswith("e8") else "v3")
    ang = LB.angle_classes(setname, stem, pairs)
    P = [dict(p, mcls=ang[p["t"]][1]) for p in pairs]
    recs = {p["t"]: dict(t=p["t"], type=p["type"], w4=p["w4"], cls=p["mcls"], cfg={}, traced=traced.get(p["t"])) for p in P}
    summ = {}
    for name, (o, mode) in outs.items():
        o_t = o
        if o.cannot_added is not None:
            rag = o.rag.copy()
            rag[:, 4] |= o.cannot_added.astype(rag.dtype)
            o_t = dataclasses.replace(o, rag=rag)
        cells = RV.pair_cells(o.s2, P)
        tr = ST.Tracer(o_t, C["units"], C["mat"], C["im"], C["core"], C["prm1"], mode)
        fmr = ST.fm_regions(cells)
        for t, c in cells.items():
            recs[t]["cfg"][name] = dict(fm=c["fm"], isplit=c["isplit"])
        for p in P:
            if p["type"] == "i" and cells[p["t"]]["isplit"]:
                recs[p["t"]]["cfg"][name]["tcls"] = tr.classify(p, fmr)[0]
        summ[name] = dict(regions=RV.region_summary(o.s2, C["prm1"].A_min_frac), hash=o.content_hash(),
                          area_frac_q=[float(x) for x in np.percentile(np.bincount(o.s2.ravel())[1:] / o.s2.size, [10, 25, 50, 75, 90, 99])],
                          v5=o.stats.get("v5"))
    return dict(set=setname, stem=stem, recs=list(recs.values()), summ=summ)


def cmd_evalC(a):
    T = labels()
    tr = json.loads(P8E.TRACE.read_text())
    traced = {R["stem"]: {r["t"]: r["cfg"]["v1"]["tcls"] for r in R["recs"] if r["type"] == "i" and r["cfg"]["v1"].get("tcls")} for R in tr}
    names = ["e8_hard_fpr0.05"] + c_names()
    res = pool(_c_one, [(s, st, T[(s, st)], names, traced.get(st, {})) for s, st in SRC.jobs_42() + SRC.jobs_38()], a.workers)
    alln = ["v1", "v3_b4"] + names
    e8 = json.loads((SRC.OUT / "phase8e" / "eval_C" / "eval.json").read_text())["per_image_hash"]
    S = dict(part="C", per_set={k: P8E.eval_tables(R, alln) for k, R in sets_of(res).items()},
             per_image_hash={r["stem"]: {k: v["hash"] for k, v in r["summ"].items()} for r in res},
             e8_reproduced=int(sum(r["summ"]["e8_hard_fpr0.05"]["hash"] == e8[r["stem"]]["C_gbt_fpr0.05"] for r in res)))
    d = OUT / "evalC"
    d.mkdir(parents=True, exist_ok=True)
    (d / "records.json").write_text(json.dumps([{k: r[k] for k in ("set", "stem", "recs")} for r in res]))
    txt = json.dumps(S, indent=1, default=float)
    (d / "evalC.json").write_text(txt)
    (d / "evalC.md").write_text(P8E.render_eval(S, alln, hashlib.sha256(txt.encode()).hexdigest()).replace(
        "Phase 8e Part C", "Phase 8f Part C (soft score in the cost-based merger)") + f"\nThe 8e hard rule rebuilt here equals its 8e region hash on {S['e8_reproduced']} / 80.\n")
    print("ok", S["e8_reproduced"])


def cmd_evalCsame(a):
    """Supplementary (not registered): each soft config against v3 at its own β (γ = 0), paired; v3 β 2 rebuilt here."""
    from phase8a_regions_v2 import paired
    T = labels()
    d = OUT / "evalC"
    res = pool(_c_one, [(s, st, T[(s, st)], ["v3_b2"], {}) for s, st in SRC.jobs_42() + SRC.jobs_38()], a.workers)
    E = json.loads((d / "evalC.json").read_text())["per_image_hash"]
    same = sum(r["summ"]["v1"]["hash"] == E[r["stem"]]["v1"] and r["summ"]["v3_b4"]["hash"] == E[r["stem"]]["v3_b4"] for r in res)
    rec = {R["stem"]: {x["t"]: x for x in R["recs"]} for R in json.loads((d / "records.json").read_text())}
    for r in res:
        for x in r["recs"]:
            rec[r["stem"]][x["t"]]["cfg"]["v3_b2"] = x["cfg"]["v3_b2"]
    R = [dict(set=r["set"], stem=r["stem"], recs=list(rec[r["stem"]].values())) for r in res]
    S = dict(v1_v3b4_hashes_equal=int(same), per_set={})
    for k, RR in sets_of(R).items():
        S["per_set"][k] = {nm: {q: paired(RR, sel, lambda x, key=key, b=f"v3_b{nm.split('_')[1][1:]}": x["cfg"][b][key], lambda x, key=key, nm=nm: x["cfg"][nm][key])
                                for q, sel, key in (("false_merge", lambda x: x["type"] in ("m", "b"), "fm"), ("i_split", lambda x: x["type"] == "i", "isplit"),
                                                    ("m_lightness", lambda x: x["type"] == "m" and x["cls"] == "lightness", "fm"),
                                                    ("m_chromatic", lambda x: x["type"] == "m" and x["cls"] == "chromatic", "fm"),
                                                    ("b", lambda x: x["type"] == "b", "fm"))} for nm in c_names()}
        S["per_set"][k]["v3_b2_vs_v1"] = {q: paired(RR, sel, lambda x, key=key: x["cfg"]["v1"][key], lambda x, key=key: x["cfg"]["v3_b2"][key])
                                          for q, sel, key in (("false_merge", lambda x: x["type"] in ("m", "b"), "fm"), ("i_split", lambda x: x["type"] == "i", "isplit"))}
    txt = json.dumps(S, indent=1, default=float)
    (d / "same_beta.json").write_text(txt)
    L = ["# Phase 8f Part C, supplementary: soft score vs the cost-based merger at the same β (γ = 0); paired Δ = soft − v3 [95% CI], weighted", "",
         f"same_beta.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`. v1 and v3 β 4 rebuilt here equal the evalC hashes on {same} / 80.", ""]
    for k, P in S["per_set"].items():
        L += [f"## The {k}", "", "| config | Δ false merge m+b | Δ shadow split | Δ m lightness | Δ m chromatic | Δ b |", "|---|---|---|---|---|---|"]
        for nm in c_names():
            L.append(f"| {nm} | " + " | ".join(P8E.f3(P[nm][q]["w"]) for q in ("false_merge", "i_split", "m_lightness", "m_chromatic", "b")) + " |")
        L += ["", f"v3 β 2 vs v1: Δ false merge {P8E.f3(P['v3_b2_vs_v1']['false_merge']['w'])}, Δ shadow split {P8E.f3(P['v3_b2_vs_v1']['i_split']['w'])}.", ""]
    (d / "same_beta.md").write_text("\n".join(L) + "\n")
    print("ok", same)


# ---------------------------------------------------------------- bundles (illum_only)
def _bundle_one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import bundle_reader as BR
    from edge_pipeline import config as CF
    from edge_pipeline import pipeline as PL
    from edge_pipeline import writer as WR
    from edge_pipeline.hashing import array_sha256
    from edge_pipeline.provenance import LOCK
    part, cname, setname, stem, out_dir = job
    cfg = CF.load(CFG_DIR / part / f"{cname}.yaml")
    run = PL.run(cfg, setname, stem)
    b = WR.bundle_from_run(run, cfg, created=CREATED)
    b.write(out_dir)
    lock = file_sha256(LOCK)
    r = BR.read_bundle(out_dir, stem, expect_env_hash=lock)
    ref = V1B / BASE
    with np.load(Path(out_dir) / f"{stem}.npz") as z:
        na = {k: z[k] for k in z.files}
    with np.load(ref / f"{stem}.npz") as z:
        oa = {k: z[k] for k in z.files}
    res = dict(config=cname, stem=stem, content_hash=b.content_hash(), reader_ok=r["content_hash"] == b.content_hash(),
               env_hash_is_lock=b.provenance["env"]["env_hash"] == lock, region_hash=b.region["meta"]["content_hash"],
               w_sha256=array_sha256(b.w), groups_in_reader=bool(np.array_equal(r["region"]["s2"], r["group_ids"])))
    same = lambda keys: all(k in na and na[k].dtype == oa[k].dtype and na[k].shape == oa[k].shape and na[k].tobytes() == oa[k].tobytes() for k in keys)
    if part == "B":     # regions v1 unchanged, w changed: region arrays, group ids, isd and the geometry term identical; w ≥ base
        keys = sorted(k for k in oa if k.startswith("region/")) + ["group_ids", "isd", "w_geom_term"]
        res |= dict(base_arrays_identical=bool(same(keys)), w_ge_base=bool((na["w"] >= oa["w"]).all()),
                    w_changed=bool(not np.array_equal(na["w"], oa["w"])))
    else:
        nonreg = sorted(k for k in oa if k != "group_ids" and not k.startswith("region/"))
        res |= dict(base_arrays_identical=bool(same(nonreg) and sorted(k for k in na if k != "group_ids" and not k.startswith("region/")) == nonreg))
    return res


def cmd_bundles(a):
    hs = make_configs(a.part)
    names = sorted(hs)
    jobs80 = SRC.jobs_42() + SRC.jobs_38()
    r1 = pool(_bundle_one, [(a.part, n, s, t, str(OUT / "bundles" / a.part / n)) for n in names for s, t in jobs80], a.workers)
    if a.part == "B":
        E = json.loads((OUT / "evalB" / "evalB.json").read_text())
        ref = lambda r: E["per_image_w_sha256"][r["stem"]][r["config"]] == r["w_sha256"] and E["per_image_region_hash"][r["stem"]][r["config"]] == r["region_hash"]
        keys = ("reader_ok", "env_hash_is_lock", "groups_in_reader", "base_arrays_identical", "w_ge_base")
    else:
        E = json.loads((OUT / "evalC" / "evalC.json").read_text())["per_image_hash"]
        ref = lambda r: E[r["stem"]][r["config"].split("_regions_v3_")[1]] == r["region_hash"]
        keys = ("reader_ok", "env_hash_is_lock", "groups_in_reader", "base_arrays_identical")
    S = {}
    for n in names:
        x = [r for r in r1 if r["config"] == n]
        S[n] = dict(n=len(x), **{k: sum(r[k] for r in x) for k in keys}, recomputed_equal=sum(bool(ref(r)) for r in x), config_hash=hs[n],
                    sha256_sorted_content_hashes=hashlib.sha256("\n".join(sorted(f"{r['stem']}:{r['content_hash']}" for r in x)).encode()).hexdigest())
        if a.part == "B":
            S[n]["w_changed"] = sum(r["w_changed"] for r in x)
    S["pass"] = all(S[n][k] == 80 for n in names for k in keys + ("recomputed_equal",))
    (OUT / f"bundles_{a.part}.json").write_text(json.dumps(dict(summary=S, run1=r1), indent=1))
    print(json.dumps(dict(part=a.part, pass_=S["pass"], **{n: {k: v for k, v in S[n].items() if k not in ("config_hash", "sha256_sorted_content_hashes")} for n in names}), indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("train", "cscores", "evalB", "evalC", "evalCsame"):
        p = sub.add_parser(n)
        p.add_argument("--workers", type=int, default=24)
    p = sub.add_parser("bundles")
    p.add_argument("--part", required=True, choices=["B", "C"])
    p.add_argument("--workers", type=int, default=20)
    a = ap.parse_args()
    dict(train=cmd_train, cscores=cmd_cscores, evalB=cmd_evalB, evalC=cmd_evalC, evalCsame=cmd_evalCsame, bundles=cmd_bundles)[a.cmd](a)


if __name__ == "__main__":
    main()
