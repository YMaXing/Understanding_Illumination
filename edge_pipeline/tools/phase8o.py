#!/usr/bin/env python3
"""Phase 8o (parallel; CPU only; train + val only): θ as score features. Definitions: METRICS.md "Phase 8o (parallel)".
Outputs under outputs/phase8o/.

    edge_pipeline/run_cpu.sh tools/phase8o.py feat [--workers 12]   # per-contour features (label-free), all 80 images
    edge_pipeline/run_cpu.sh tools/phase8o.py run                   # Parts 1–3: redundancy, refits, labelled contours
"""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase8b_regions import pool  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import file_sha256  # noqa: E402

OUT = SRC.OUT / "phase8o"
FEAT = OUT / "features"
F8F = SRC.OUT / "phase8f" / "score" / "features"
R8G = SRC.OUT / "phase8g" / "records"
SEGD = SRC.OUT / "phase8j" / "seg" / "bplus"
CS8F = SRC.OUT / "phase8f" / "cscores"
CS8J = SRC.OUT / "phase8j" / "cscores"
CHOICE8F = SRC.OUT / "phase8f" / "score" / "choice.json"
V1 = SRC.OUT / "bundles" / "working_default_regions_v1"
LABELS = SRC.OUT / "phase8j" / "annotation_queue" / "labels_yueren_2026-11-30.csv"
LABELS_SHA = "58fb7298cc67d36deccef8fe7a8944a0a76a6394f2d31dbacd9c9b50ec2dae03"
X084 = "taiwei_cui_084"
TH = ("theta", "zperp")
SEG = ("seg_bshare", "seg_sides")
MARKS = ("0.01", "0.05")


# ---------------------------------------------------------------- features (label-free)
def _feat_one(job):
    import cv2
    cv2.setNumThreads(1)
    SRC.ie_path()
    import annotate_pairs as AP
    import common as C
    import importance as IM
    from edge_pipeline import adapters as AD
    from edge_pipeline import bundle_reader as BR
    from edge_pipeline import cues as CU
    from edge_pipeline import regions_v4 as R4
    from edge_pipeline import shadow_score as SS
    from edge_pipeline import theta_8o as T8
    from edge_pipeline.provenance import LOCK
    setname, stem = job
    ev, _, _ = AD.load(setname, stem)
    img = C.load_rgb(AD.image_inputs(setname, stem)["image"])
    p, valid = C.log_rgb(img), C.valid_mask(img)
    isd = BR.read_bundle(V1, stem, expect_env_hash=file_sha256(LOCK))["isd"].astype(np.float64)
    rho = R4.load_rho(stem)
    ctx = SS.Context(ev, rho)
    P_ = rho["pts"]
    bad = np.zeros(valid.shape, bool)
    H, W = valid.shape
    pl = {}
    for r0, c0, s, cid, dr, dc in zip(P_["pr"], P_["pc"], P_["depth"], P_["contour"], P_["dark_r"], P_["dark_c"]):
        if not s < 0:
            continue
        br, bc = int(np.clip(2 * r0 - dr, 0, H - 1)), int(np.clip(2 * c0 - dc, 0, W - 1))
        md, nd = AP.patch_stats(p, valid, bad, int(dr), int(dc), CU.Q_HALF)[0], AP.patch_stats(isd, valid, bad, int(dr), int(dc), CU.Q_HALF)[0]
        nbr_ = AP.patch_stats(isd, valid, bad, br, bc, CU.Q_HALF)[0]
        if not all(np.all(np.isfinite(x)) for x in (md, nd, nbr_)):
            continue
        nb = nd / np.linalg.norm(nd) + nbr_ / np.linalg.norm(nbr_)
        pl.setdefault(int(cid), []).append((md, nb / np.linalg.norm(nb), float(s)))
    feats = SS.contour_features(ctx, None, pl)
    seg = json.loads((SEGD / f"{stem}.json").read_text())["contours"]
    lab = ctx.lab
    ids = np.array(sorted(int(k) for k in np.unique(lab) if k > 0), int)
    noise = C.estimate_noise_robust(img)
    L4 = IM.smooth(IM.lum(img), 4)
    th = T8.side_steps(p, valid, lab, ids, L4, isd, T8.log_var(img, noise))
    cl = T8.clutter(lab, ids, ev.get("step.raw"))
    out = {}
    for c in ids:
        c = int(c)
        f = dict(feats.get(c, {}))
        f.update(seg.get(str(c), dict(seg_bshare=float("nan"), seg_sides=float("nan"))))
        f.update(th.get(c, dict(theta=float("nan"), zperp=float("nan"))))
        f["clutter"] = cl.get(c, float("nan"))
        f["scored"] = c in feats
        out[c] = f
    FEAT.mkdir(parents=True, exist_ok=True)
    (FEAT / f"{stem}.json").write_text(json.dumps(dict(set=setname, stem=stem, split=SRC.split_of(stem), noise=[list(map(float, x)) for x in noise],
                                                       contours={str(k): v for k, v in out.items()}), default=float))
    return dict(stem=stem, n=len(out), theta_defined=int(sum(np.isfinite(v["theta"]) for v in out.values())))


def cmd_feat(a):
    res = pool(_feat_one, SRC.jobs_42() + SRC.jobs_38(), a.workers)
    man = {r["stem"]: file_sha256(FEAT / f"{r['stem']}.json") for r in sorted(res, key=lambda r: r["stem"])}
    (FEAT / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(dict(images=len(res), contours=sum(r["n"] for r in res), theta_defined=sum(r["theta_defined"] for r in res),
                          manifest_sha256=file_sha256(FEAT / "manifest.json")), indent=1))


# ---------------------------------------------------------------- shared loading
def load_all():
    man = json.loads((FEAT / "manifest.json").read_text())
    CF = {}
    for st, sha in man.items():
        if file_sha256(FEAT / f"{st}.json") != sha:
            raise SystemExit(f"{st}: feature file differs from its manifest")
        x = json.loads((FEAT / f"{st}.json").read_text())
        CF[st] = dict(set=x["set"], split=x["split"], c={int(k): v for k, v in x["contours"].items()})
    F = {}
    for st in CF:
        x = json.loads((F8F / f"{st}.json").read_text())
        seg = json.loads((SEGD / f"{st}.json").read_text())["pairs"]
        cid = {r["t"]: r["cid"] for r in json.loads((R8G / f"{st}.json").read_text())["pairs"]}
        for r in x["pairs"]:
            if not r.get("valid"):
                continue
            c = cid.get(r["t"])
            cf = CF[st]["c"].get(c, {}) if c else {}
            r["f"] = dict(r["f"]) | seg[r["t"]] | {k: cf.get(k, float("nan")) for k in TH}
            r["cid"] = c
        F[st] = x
    return CF, F


def splits_of(F):
    tr = sorted(s for s, x in F.items() if x["split"] == "train")
    va = sorted(s for s, x in F.items() if x["split"] == "val")
    return dict(train_oof=tr, val=va, val_no084=[s for s in va if s != X084],
                **{"42": sorted(s for s, x in F.items() if x["set"] != SRC.FRESH_SET), "38": sorted(s for s, x in F.items() if x["set"] == SRC.FRESH_SET)})


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic) if len(a) > 2 else float("nan")


# ---------------------------------------------------------------- Part 1
def part1(CF, F):
    import phase8f as P8F
    from edge_pipeline import harness as HA
    out = {}
    lite = {}
    for st, x in F.items():
        lite[st] = {r["cid"] for r in x["pairs"] if r.get("valid") and P8F.tgt(r) and r.get("cid")}
    sets = {"42": [s for s in CF if CF[s]["set"] != SRC.FRESH_SET], "38": [s for s in CF if CF[s]["set"] == SRC.FRESH_SET], "all80": sorted(CF)}
    for feat in TH:
        for pop in ("overall", "lightness_like_m"):
            for nm, stems in sets.items():
                rows = [(i, c[feat], c["D"]) for i, s in enumerate(stems) for k, c in CF[s]["c"].items()
                        if (pop == "overall" or k in lite[s]) and np.isfinite(c.get(feat, np.nan)) and np.isfinite(c.get("D", np.nan))]
                A = np.array(rows, float).reshape(-1, 3)
                e = dict(n=len(A), spearman=spearman(A[:, 1], A[:, 2]), pearson=float(np.corrcoef(A[:, 1], A[:, 2])[0, 1]) if len(A) > 2 else float("nan"))
                if nm == "all80" and len(A) > 2:
                    img = A[:, 0].astype(int)
                    by = [np.flatnonzero(img == i) for i in range(len(stems))]
                    bs = []
                    for row in HA.boot_index(len(stems)):
                        ix = np.concatenate([by[i] for i in row])
                        if len(ix) > 2:
                            bs.append(spearman(A[ix, 1], A[ix, 2]))
                    e["spearman_ci95"] = HA.ci(bs)
                out.setdefault(feat, {}).setdefault(pop, {})[nm] = e
        for nm, sel in (("pairs_lightness_like_m", P8F.tgt), ("pairs_shadow", P8F.ctl), ("pairs_both_classes", lambda r: P8F.tgt(r) or P8F.ctl(r))):
            A = np.array([(r["f"][feat], r["f"]["D"]) for x in F.values() for r in x["pairs"] if r.get("valid") and sel(r)
                          and np.isfinite(r["f"][feat]) and np.isfinite(r["f"].get("D", np.nan))], float).reshape(-1, 2)
            out[feat].setdefault("pair_level", {})[nm] = dict(n=len(A), spearman=spearman(A[:, 0], A[:, 1]),
                                                             pearson=float(np.corrcoef(A[:, 0], A[:, 1])[0, 1]) if len(A) > 2 else float("nan"))
    return out


# ---------------------------------------------------------------- Part 2
SCORES = {"frozen": None, "deployable": SEG}


def names_of(score, with_theta):
    from edge_pipeline import shadow_score as SS
    return tuple(SS.FEATURES) + (SEG if score == "deployable" else ()) + (TH if with_theta else ())


def model_for(m, st):
    return m["fold_models"][m["folds"][st]] if st in m["folds"] else m["full"]


def gates(models, CF):
    """The registered reproduction gates on the two baselines."""
    from edge_pipeline import shadow_score as SS
    G = {}
    ch = json.loads(CHOICE8F.read_text())
    fz = models[("frozen", False)]
    G["frozen_oof_auc"] = dict(got=fz["report"]["train_oof"]["auc"]["value"], want=ch["v1_gbt_oof"])
    G["frozen_thresholds"] = dict(got=fz["m"]["thresholds"], want=ch["thresholds"])
    t8j = json.loads((CS8J / "thresholds.json").read_text())["thresholds"]
    G["deployable_thresholds"] = dict(got=models[("deployable", False)]["m"]["thresholds"], want=t8j)
    ok = abs(G["frozen_oof_auc"]["got"] - G["frozen_oof_auc"]["want"]) <= 1e-9
    for k in ("frozen_thresholds", "deployable_thresholds"):
        ok &= all(abs(G[k]["got"][f] - G[k]["want"][f]) <= 1e-9 for f in G[k]["want"])
    worst = {}
    for score, cache in (("frozen", CS8F), ("deployable", CS8J)):
        m = models[(score, False)]["m"]
        names = names_of(score, False)
        dmax = 0.0
        for st, x in CF.items():
            with np.load(cache / f"{st}.npz") as z:
                ids, lg = z["ids"], z["logit"]
            mine = np.array(sorted(k for k, v in x["c"].items() if v["scored"]), int)
            if not np.array_equal(ids, mine):
                raise SystemExit(f"gate: {score} {st}: contour ids differ from the cache")
            got = SS.score(model_for(m, st), SS.raw_matrix([x["c"][int(i)] for i in ids], names)) if len(ids) else np.zeros(0)
            dmax = max(dmax, float(np.max(np.abs(got - lg))) if len(ids) else 0.0)
        worst[score] = dmax
        ok &= dmax <= 1e-9
    G["contour_logit_max_abs_diff"] = worst
    G["pass"] = bool(ok)
    return G


def gain_ci(F, scA, scB, stems, thrA, thrB, f="0.05"):
    import phase8f as P8F
    from edge_pipeline import harness as HA
    d, c = np.zeros(len(stems)), np.zeros(len(stems))
    for i, s in enumerate(stems):
        for r in F[s]["pairs"]:
            if r.get("valid") and P8F.tgt(r):
                d[i] += float(scB[(s, r["t"])] >= thrB[f]) - float(scA[(s, r["t"])] >= thrA[f])
                c[i] += 1
    bs = [d[row].sum() / c[row].sum() for row in HA.boot_index(len(stems)) if c[row].sum()]
    return dict(gain=float(d.sum() / c.sum()), ci95=HA.ci(bs))


def part2(F):
    import phase8f as P8F
    from edge_pipeline import shadow_score as SS
    S = splits_of(F)
    models = {}
    for score in SCORES:
        for wt in (False, True):
            names = names_of(score, wt)
            m, sc = P8F.cv(F, "gbt", names)
            models[(score, wt)] = dict(m=m, sc=sc, names=list(names), report={sp: P8F.report(F, sc, st, m["thresholds"]) for sp, st in S.items()},
                                       importances=SS.importances(m["full"]))
            print(score, "θ" if wt else "base", "train OOF AUC %.4f" % models[(score, wt)]["report"]["train_oof"]["auc"]["value"], flush=True)
    gains = {}
    for score in SCORES:
        A, B = models[(score, False)], models[(score, True)]
        gains[score] = {sp: gain_ci(F, A["sc"], B["sc"], st, A["m"]["thresholds"], B["m"]["thresholds"]) for sp, st in S.items()}
    return models, gains


# ---------------------------------------------------------------- Part 2b
def read_labels():
    if file_sha256(LABELS) != LABELS_SHA:
        raise SystemExit("labels file differs from the registered SHA-256")
    with open(LABELS, newline="") as f:
        return [dict(stem=r["stem"], cid=int(r["contour_id"]), label=r["label"]) for r in csv.DictReader(f)]


def part2b(CF, models):
    import phase8e as P8E
    from edge_pipeline import shadow_score as SS
    Lb = read_labels()
    tr_cl = np.array([v["clutter"] for s, x in CF.items() if x["split"] == "train" for v in x["c"].values() if np.isfinite(v["clutter"])])
    cl = np.array([CF[r["stem"]]["c"][r["cid"]]["clutter"] for r in Lb])
    cuts = dict(primary=float(np.percentile(cl, 90)), secondary=float(np.percentile(tr_cl, 90)))
    for r, v in zip(Lb, cl):
        if CF[r["stem"]]["split"] != "train":
            raise SystemExit("a labelled contour is not on a train image")
        if not CF[r["stem"]]["c"][r["cid"]]["scored"]:
            raise SystemExit(f"labelled contour {r['stem']} {r['cid']} has no score features")
        r["clutter"] = float(v)
        for k, t in cuts.items():
            r[f"cluttered_{k}"] = bool(v >= t and v > 0)
        r["set"] = "38" if CF[r["stem"]]["set"] == SRC.FRESH_SET else "42"
    for key, e in models.items():
        m, names = e["m"], tuple(e["names"])
        for r in Lb:
            r[f"logit_{key[0]}_{'theta' if key[1] else 'base'}"] = float(SS.score(model_for(m, r["stem"]), SS.raw_matrix([CF[r["stem"]]["c"][r["cid"]]], names))[0])
    subsets = {"all": lambda r: True, "cluttered (primary)": lambda r: r["cluttered_primary"], "not cluttered (primary)": lambda r: not r["cluttered_primary"],
               "cluttered (secondary)": lambda r: r["cluttered_secondary"], "not cluttered (secondary)": lambda r: not r["cluttered_secondary"],
               "42 images": lambda r: r["set"] == "42", "38 images": lambda r: r["set"] == "38"}
    out = dict(cuts=cuts, counts={}, results={})
    for sn, sel in subsets.items():
        R = [r for r in Lb if sel(r)]
        out["counts"][sn] = {lb: sum(r["label"] == lb for r in R) for lb in ("material", "shadow", "both", "unsure")}
        stems = sorted({r["stem"] for r in R})
        si = {s: i for i, s in enumerate(stems)}
        for key, e in models.items():
            k = f"{key[0]}_{'theta' if key[1] else 'base'}"
            lg = lambda lb: [(si[r["stem"]], r[f"logit_{k}"]) for r in R if r["label"] == lb]
            thr = e["m"]["thresholds"]
            res = dict(auc=P8E._auc_ci(lg("material"), lg("shadow"), len(stems)))
            for lb in ("material", "shadow", "both"):
                v = np.array([x[1] for x in lg(lb)])
                res[lb] = dict(n=len(v), median_logit=float(np.median(v)) if len(v) else None,
                               **{f"at_{f}": dict(k=int((v >= thr[f]).sum()), share=float((v >= thr[f]).mean()) if len(v) else None) for f in MARKS})
            out["results"].setdefault(sn, {})[k] = res
    return out, Lb


# ---------------------------------------------------------------- run
def qualify(models, gains):
    Q = {}
    for score in SCORES:
        A, B = models[(score, False)]["report"], models[(score, True)]["report"]
        for sp in ("val", "val_no084"):
            g = B[sp]["recall_at_train_thresholds"]["0.05"] - A[sp]["recall_at_train_thresholds"]["0.05"]
            fpr = B[sp]["fpr_at_train_thresholds"]["0.05"]
            Q.setdefault(score, {})[sp] = dict(gain=g, gain_ci95=gains[score][sp]["ci95"], realised_fpr=fpr,
                                               qualifies=bool(g >= 0.05 and 0.035 <= fpr <= 0.065))
        Q[score]["train_oof_gain"] = gains[score]["train_oof"]
        Q[score]["verdict"] = Q[score]["val"]["qualifies"]
    return Q


def cmd_run(a):
    CF, F = load_all()
    P1 = part1(CF, F)
    models, gains = part2(F)
    G = gates(models, CF)
    if not G["pass"]:
        (OUT / "gates.json").write_text(json.dumps(G, indent=1, default=float))
        raise SystemExit(f"reproduction gates failed: {json.dumps(G, default=float)}")
    P2b, Lb = part2b(CF, models)
    Q = qualify(models, gains)
    res = dict(feature_manifest_sha256=file_sha256(FEAT / "manifest.json"), gates=G, part1=P1,
               part2={f"{s}_{'theta' if w else 'base'}": dict(names=e["names"], thresholds=e["m"]["thresholds"], report=e["report"], importances=e["importances"])
                      for (s, w), e in models.items()},
               gains=gains, part2b=P2b, part3=Q)
    OUT.mkdir(parents=True, exist_ok=True)
    for (s, w), e in models.items():
        (OUT / f"model_{s}_{'theta' if w else 'base'}.json").write_text(json.dumps(e["m"]))
    with open(OUT / "labelled_scores.csv", "w", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=list(Lb[0]))
        w_.writeheader()
        w_.writerows(Lb)
    txt = json.dumps(res, indent=1, default=float)
    (OUT / "results.json").write_text(txt)
    (OUT / "results.md").write_text(render(res, hashlib.sha256(txt.encode()).hexdigest()))
    print((OUT / "results.md").read_text())


def f3(d):
    return f"{d['value']:.3f} [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]"


def render(R, sha):
    L = ["# Phase 8o: θ as score features", "", f"results.json SHA-256 `{sha}`. Definitions: METRICS.md \"Phase 8o (parallel)\".", "",
         f"Reproduction gates: **{'pass' if R['gates']['pass'] else 'FAIL'}** (frozen OOF AUC {R['gates']['frozen_oof_auc']['got']:.5f} vs recorded "
         f"{R['gates']['frozen_oof_auc']['want']:.5f}; contour logits max |Δ| frozen {R['gates']['contour_logit_max_abs_diff']['frozen']:.1e}, "
         f"deployable {R['gates']['contour_logit_max_abs_diff']['deployable']:.1e}).", "", "## Part 1: redundancy with D (mat.fine_D)", "",
         "| feature | population | 42: n, Spearman, Pearson | 38 | all 80 (Spearman 95% CI) |", "|---|---|---|---|---|"]
    for ft, E in R["part1"].items():
        for pop in ("overall", "lightness_like_m"):
            e = E[pop]
            c = lambda x: f"{x['n']}, {x['spearman']:.3f}, {x['pearson']:.3f}"
            ci = e["all80"].get("spearman_ci95", [float("nan")] * 2)
            L.append(f"| {ft} | contours, {pop} | {c(e['42'])} | {c(e['38'])} | {c(e['all80'])} [{ci[0]:.3f}, {ci[1]:.3f}] |")
        for nm, e in E["pair_level"].items():
            L.append(f"| {ft} | {nm} | | | {e['n']}, {e['spearman']:.3f}, {e['pearson']:.3f} |")
    L += ["", "## Part 2: refits (8f protocol; lightness-like m pairs vs shadow pairs; marks = out-of-fold train 1% / 5% shadow quantiles)", "",
          "| score | split | AUC [CI] | recall @1% / @5% | realised shadow FPR @1% / @5% | recall gain @5% with θ [CI] |", "|---|---|---|---|---|---|"]
    for s in SCORES:
        for w in ("base", "theta"):
            e = R["part2"][f"{s}_{w}"]
            for sp, v in e["report"].items():
                g = R["gains"][s][sp]
                L.append(f"| {s} {'+ θ' if w == 'theta' else 'baseline'} | {sp} | {f3(v['auc'])} | "
                         f"{v['recall_at_train_thresholds']['0.01']:.3f} / {v['recall_at_train_thresholds']['0.05']:.3f} | "
                         f"{v['fpr_at_train_thresholds']['0.01']:.3f} / {v['fpr_at_train_thresholds']['0.05']:.3f} | "
                         + (f"{g['gain']:+.3f} [{g['ci95'][0]:+.3f}, {g['ci95'][1]:+.3f}]" if w == "theta" else "") + " |")
    L += ["", "Importances (full with-θ models):"]
    for s in SCORES:
        imp = R["part2"][f"{s}_theta"]["importances"]
        L.append(f"- {s}: " + ", ".join(f"{n} {v:.3f}" for n, v in sorted(imp.items(), key=lambda kv: -kv[1])))
    P = R["part2b"]
    L += ["", "## Part 2b: the owner's 200 labelled hard contours (train images; fold models)", "",
          "Selection caveat: the queue holds contours that relax and that the deployable score called shadow-like (logit < 0), least confident first; "
          "these numbers describe the scores inside that slice. Unsure excluded; 'both' reported apart.", "",
          f"Clutter cut (90th percentile): primary (the 200) {P['cuts']['primary']:.4f}; secondary (all train contours) {P['cuts']['secondary']:.4f}.", "",
          "| subset | counts m / s / both / unsure | model | AUC m vs s [CI] | material ≥ 1% / 5% mark | shadow ≥ 1% / 5% | both ≥ 1% / 5% | median logit m / s |",
          "|---|---|---|---|---|---|---|---|"]
    for sn, E in P["results"].items():
        c = P["counts"][sn]
        for k, e in E.items():
            a = lambda lb, f: f"{e[lb][f'at_{f}']['k']}/{e[lb]['n']}"
            ml = lambda lb: "–" if e[lb]["median_logit"] is None else f"{e[lb]['median_logit']:.2f}"
            L.append(f"| {sn} | {c['material']} / {c['shadow']} / {c['both']} / {c['unsure']} | {k} | {f3(e['auc'])} | "
                     f"{a('material', '0.01')} / {a('material', '0.05')} | {a('shadow', '0.01')} / {a('shadow', '0.05')} | "
                     f"{a('both', '0.01')} / {a('both', '0.05')} | {ml('material')} / {ml('shadow')} |")
    L += ["", "## Part 3: qualification (val recall gain at the OOF 5% mark ≥ +0.05, realised val shadow FPR in [0.035, 0.065])", "",
          "| score | split | gain [CI] | realised FPR @5% (with θ) | qualifies |", "|---|---|---|---|---|"]
    for s, E in R["part3"].items():
        for sp in ("val", "val_no084"):
            e = E[sp]
            L.append(f"| {s} | {sp} | {e['gain']:+.3f} [{e['gain_ci95'][0]:+.3f}, {e['gain_ci95'][1]:+.3f}] | {e['realised_fpr']:.3f} | {'yes' if e['qualifies'] else 'no'} |")
        g = E["train_oof_gain"]
        L.append(f"| {s} | train_oof (reported) | {g['gain']:+.3f} [{g['ci95'][0]:+.3f}, {g['ci95'][1]:+.3f}] | | |")
    L += ["", "Nothing is adopted."]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("feat", "run"))
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    dict(feat=cmd_feat, run=cmd_run)[a.cmd](a)


if __name__ == "__main__":
    main()
