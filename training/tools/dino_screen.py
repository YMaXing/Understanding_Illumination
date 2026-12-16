#!/usr/bin/env python3
"""Report-only screen C (owner, 2026-12-14; not registered; no solves): DINO dense features as material-edge evidence.
Reads the feature grids of dino_feats.py and the pair list of the Vistas screen (screen A).

    training/run_cpu.sh tools/dino_screen.py --models dinov2 dinov3_7b

Pairs, populations and end patches exactly as semseg_screen / screen A (pipeline_study/semseg/screen_vistas/pairs.json,
SHA-256 recorded): the 2,275 shadow (i) and 1,980 material (m) pairs of the 60 train images; c-relaxed, c failing,
lightness-like, both; acharya_mrudula_039's 25 failing material pairs and its shadow pairs (val, diagnostic).
Score (owner's protocol): per pair, the cosine distance 1 - cos(f_A, f_B) between the two ends' mean patch features.
An end's mean feature = the mean, over the pixels of its square patch (half-width r around the rounded endpoint, clipped
to the image, as patch_label), of the feature grid sampled bilinearly at each pixel centre (token centres at
((j + 0.5) * patch) in the resized input, mapped back to image coordinates).
Report per model:
  - the score distributions (quantiles; histogram figure) for shadow and material pairs;
  - AUC (material vs shadow; ties count 1/2), with a 95% image-bootstrap interval (2,000 resamples of the 60 images, seed 0);
    also each material subset against all shadow pairs;
  - the threshold that calls 5% or fewer of shadow pairs "different": tau = the (a+1)-th largest shadow score,
    a = floor(0.05 n_shadow); different := score > tau;
  - material pairs separated at tau (overall, c-relaxed, c failing, lightness-like, c failing and lightness-like), with a
    95% image-bootstrap interval in which tau is re-derived in every resample;
  - out-of-fold check (reading, flagged): 5-fold image cross-fit (seed 0), tau from four folds' shadow pairs applied to
    the fifth, pooled;
  - acharya_mrudula_039 at the train tau: its 25 failing material pairs and its shadow pairs;
  - agreement with Vistas (screen A, t = 0) and SAM 2.1 on the same pairs;
  - run time per image (feature extraction, from dino_feats) and per query (pair scoring).
Verdict (owner): passes when 5% or fewer of shadow pairs are called different and material separation among c's failing
lightness-like pairs is clearly above 0, read as: the bootstrap interval's lower end above 0 (literal) and above the chance
level, the shadow share called different (an uninformative distance separates that share of material pairs too). The
chance reading was added after DINOv2's numbers were first seen; for DINOv3 it is stated before any DINOv3 number.
Writes <Project>/pipeline_study/semseg/<out-name>/: results.json, scores.json, hist.png.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

PROJECT = PP.root("project")  # project folder (project_paths.py)
SEM = PP.root("pipeline_study") / "semseg"
PAIRS = SEM / "screen_vistas" / "pairs.json"
TAGS = {"dinov2": "dinov2_giant_reg", "dinov3_7b": "dinov3_vit7b16", "dinov3_hplus": "dinov3_vith16plus"}
DEV = "acharya_mrudula_039"
NBOOT, SEED, KFOLD = 2000, 0, 5
POPS = dict(i_all=lambda q: q["type"] == "i", i_c_relaxed=lambda q: q["type"] == "i" and q["c_relaxed"],
            m_all=lambda q: q["type"] == "m", m_c_relaxed=lambda q: q["type"] == "m" and q["c_relaxed"],
            m_c_failing=lambda q: q["type"] == "m" and q["c_fail"], m_lightness=lambda q: q["type"] == "m" and q["lightness"],
            m_c_failing_lightness=lambda q: q["type"] == "m" and q["c_fail"] and q["lightness"])


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def end_mean(F, x, y, r, H, W, Hp, Wp, patch):
    """Mean over the end's square patch of the bilinearly sampled feature grid F (h, w, D)."""
    h, w = F.shape[:2]
    xs = np.arange(max(x - r, 0), min(x + r, W - 1) + 1)
    ys = np.arange(max(y - r, 0), min(y + r, H - 1) + 1)
    u = np.clip((xs + 0.5) * (Wp / W) / patch - 0.5, 0, w - 1)                 # token-grid coordinates
    v = np.clip((ys + 0.5) * (Hp / H) / patch - 0.5, 0, h - 1)
    u0, v0 = np.minimum(np.floor(u).astype(int), w - 2 if w > 1 else 0), np.minimum(np.floor(v).astype(int), h - 2 if h > 1 else 0)
    fu, fv = u - u0, v - v0
    wx = np.zeros((len(xs), w))
    wx[np.arange(len(xs)), u0] += 1 - fu
    wx[np.arange(len(xs)), np.minimum(u0 + 1, w - 1)] += fu
    wy = np.zeros((len(ys), h))
    wy[np.arange(len(ys)), v0] += 1 - fv
    wy[np.arange(len(ys)), np.minimum(v0 + 1, h - 1)] += fv
    Wt = np.outer(wy.mean(0), wx.mean(0))                                       # separable: mean of products = product of means
    nz = Wt > 0
    return (Wt[nz][:, None] * F[nz].astype(np.float64)).sum(0)


def cosdist(a, b):
    return float(1.0 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if len(pos) == 0 or len(neg) == 0:
        return None
    allv = np.concatenate([pos, neg])
    from scipy.stats import rankdata
    rk = rankdata(allv)
    return float((rk[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def tau_of(neg):
    s = np.sort(np.asarray(neg))[::-1]
    a = int(np.floor(0.05 * len(s)))
    return float(s[a])


def ci(v):
    v = np.asarray([x for x in v if x is not None], float)
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] if len(v) else None


def screen(model, rows, train):
    tag = TAGS[model]
    meta = json.loads((SEM / tag / "model.json").read_text())
    patch = meta["patch_size"]
    t0 = time.perf_counter()
    nq = 0
    for s in sorted({q["image"] for q in rows}):
        js = json.loads((SEM / tag / f"{s}.json").read_text())
        F = np.load(SEM / tag / f"{s}.npz")["feat"]
        if hashlib.sha256(np.ascontiguousarray(F).tobytes()).hexdigest() != js["feat_sha256"]:
            raise SystemExit(f"{tag}/{s}: feature hash mismatch")
        H, W, (Hp, Wp) = js["H"], js["W"], js["input_size"]
        for q in rows:
            if q["image"] == s:
                fa = end_mean(F, *q["A"], H, W, Hp, Wp, patch)
                fb = end_mean(F, *q["B"], H, W, Hp, Wp, patch)
                q[f"{model}_d"] = cosdist(fa, fb)
                nq += 1
    t_score = time.perf_counter() - t0
    tr = [q for q in rows if q["image"] != DEV]
    key = f"{model}_d"
    d = {nm: np.array([q[key] for q in tr if f(q)]) for nm, f in POPS.items()}
    tau = tau_of(d["i_all"])
    res = dict(model=meta["model"], snapshot=meta["snapshot"], licence=meta["licence"], licence_files_sha256=meta["licence_files_sha256"],
               weights_sha256=meta["weights_sha256"], dtype=meta["dtype"], n_params=meta["n_params"], patch_size=patch,
               num_register_tokens=meta["num_register_tokens"], hidden_size=meta["hidden_size"], resolution=meta["resolution"], scale=meta.get("scale", 1.0),
               effective_patch_px=meta.get("effective_patch_px", float(patch)),
               transformers=meta["transformers"], torch=meta["torch"])
    qs = (0.05, 0.25, 0.5, 0.75, 0.95)
    res["distributions"] = {nm: dict(n=int(len(v)), mean=float(v.mean()), quantiles={str(p): float(np.quantile(v, p)) for p in qs}) for nm, v in d.items()}
    res["auc_m_vs_i"] = {nm: auc(d[nm], d["i_all"]) for nm in POPS if nm.startswith("m_")}
    res["tau"] = tau
    res["shadow_called_different"] = {nm: dict(n=int(len(d[nm])), called=int((d[nm] > tau).sum()), share=float((d[nm] > tau).mean())) for nm in ("i_all", "i_c_relaxed")}
    res["material_separated"] = {nm: dict(n=int(len(d[nm])), separated=int((d[nm] > tau).sum()), share=float((d[nm] > tau).mean())) for nm in POPS if nm.startswith("m_")}
    # image bootstrap: AUC, and separation with tau re-derived per resample
    rng = np.random.default_rng(SEED)
    by = {s: [q for q in tr if q["image"] == s] for s in train}
    bA, bS = {nm: [] for nm in res["auc_m_vs_i"]}, {nm: [] for nm in res["material_separated"]}
    bI = []
    for _ in range(NBOOT):
        smp = [q for s in rng.choice(train, len(train), replace=True) for q in by[s]]
        dd = {nm: np.array([q[key] for q in smp if f(q)]) for nm, f in POPS.items()}
        tb = tau_of(dd["i_all"])
        bI.append(float((dd["i_all"] > tb).mean()))
        for nm in bA:
            bA[nm].append(auc(dd[nm], dd["i_all"]))
            bS[nm].append(float((dd[nm] > tb).mean()) if len(dd[nm]) else None)
    res["auc_ci95"] = {nm: ci(v) for nm, v in bA.items()}
    res["material_separated_ci95"] = {nm: ci(v) for nm, v in bS.items()}
    # out-of-fold tau (5-fold image cross-fit)
    perm = np.random.default_rng(SEED).permutation(train)
    fold = {s: k % KFOLD for k, s in enumerate(perm)}
    oof = {}
    for k in range(KFOLD):
        tk = tau_of([q[key] for q in tr if q["type"] == "i" and fold[q["image"]] != k])
        for q in tr:
            if fold[q["image"]] == k:
                oof[(q["image"], q["id"])] = q[key] > tk
    res["oof"] = {nm: dict(n=int(sum(1 for q in tr if f(q))), called=int(sum(oof[(q["image"], q["id"])] for q in tr if f(q))),
                           share=float(np.mean([oof[(q["image"], q["id"])] for q in tr if f(q)]))) for nm, f in POPS.items()}
    # agreement with Vistas (t = 0) and SAM 2.1
    agree = {}
    for nm in ("i_all", "m_all", "m_c_failing_lightness"):
        rr = [q for q in tr if POPS[nm](q)]
        dn = np.array([q[key] > tau for q in rr])
        vs = np.array([bool(q["vistas_sep0"]) if q["vistas_sep0"] is not None else False for q in rr])
        sm = np.array([q["sam"] for q in rr])
        agree[nm] = dict(n=len(rr), dino=int(dn.sum()), vistas=int(vs.sum()), sam21=int(sm.sum()), dino_and_vistas=int((dn & vs).sum()),
                         dino_only_vs_vistas=int((dn & ~vs).sum()), union_dino_vistas=int((dn | vs).sum()), dino_and_sam21=int((dn & sm).sum()))
    res["agreement"] = agree
    dv = [q for q in rows if q["image"] == DEV]
    dfail, di = [q for q in dv if q["dev_fail"]], [q for q in dv if q["type"] == "i"]
    res["dev_039"] = dict(failing_m=len(dfail), failing_m_separated=int(sum(q[key] > tau for q in dfail)),
                          shadow=len(di), shadow_called=int(sum(q[key] > tau for q in di)),
                          failing_m_scores=dict(median=float(np.median([q[key] for q in dfail])), max=float(max(q[key] for q in dfail))),
                          shadow_scores=dict(median=float(np.median([q[key] for q in di])), max=float(max(q[key] for q in di))),
                          auc_failing_m_vs_shadow=auc([q[key] for q in dfail], [q[key] for q in di]))
    stems = sorted({q["image"] for q in rows})
    tm = [json.loads((SEM / tag / f"{s}.json").read_text())["seconds"] for s in stems]
    gm = [json.loads((SEM / tag / f"{s}.json").read_text())["gpu_max_allocated_mib"] for s in stems]
    ep = [js for s in stems for js in json.loads((SEM / tag / f"{s}.json").read_text()).get("effective_patch_px", [])]
    res["effective_patch_px_range"] = [float(min(ep)), float(max(ep))] if ep else None
    res["run_time"] = dict(per_image_s=dict(median=float(np.median(tm)), mean=float(np.mean(tm)), max=float(np.max(tm))),
                           model_load_s=meta["load_seconds"], gpu_peak_mib_max=float(np.max(gm)),
                           per_query_ms=1000 * t_score / nq, n_queries=nq, scoring_note="CPU; includes loading each image's grid and hash check")
    cf = res["material_separated"]["m_c_failing_lightness"]
    lo = res["material_separated_ci95"]["m_c_failing_lightness"][0]
    sh = res["shadow_called_different"]["i_all"]["share"]
    # an uninformative score called "different" at a 5% shadow threshold separates ~5% of material pairs by chance, so
    # "clearly above 0" is also read against that chance level (added after the DINOv2 numbers were first seen; flagged)
    res["verdict"] = dict(shadow_share=sh, cfl_share=cf["share"], cfl_ci95_lo=lo, chance_level=sh,
                          passes=bool(sh <= 0.05 and lo > 0), passes_above_chance=bool(sh <= 0.05 and lo > sh))
    return res


def hist(rows, models, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, len(models), figsize=(5.2 * len(models), 3.6), squeeze=False)
    tr = [q for q in rows if q["image"] != DEV]
    for k, m in enumerate(models):
        a = ax[0, k]
        di = np.array([q[f"{m}_d"] for q in tr if q["type"] == "i"])
        dm = np.array([q[f"{m}_d"] for q in tr if q["type"] == "m"])
        dc = np.array([q[f"{m}_d"] for q in tr if POPS["m_c_failing_lightness"](q)])
        bins = np.linspace(0, max(di.max(), dm.max()), 60)
        a.hist(di, bins, alpha=0.55, density=True, label=f"shadow (n={len(di)})", color="#4477aa")
        a.hist(dm, bins, alpha=0.55, density=True, label=f"material (n={len(dm)})", color="#ee6677")
        a.hist(dc, bins, density=True, histtype="step", lw=1.4, label=f"c failing lightness-like (n={len(dc)})", color="#222222")
        a.axvline(tau_of(di), color="k", ls="--", lw=1)
        a.set_title(TAGS[m], fontsize=10)
        a.set_xlabel("cosine distance between end means")
        a.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, choices=sorted(TAGS))
    ap.add_argument("--out-name", default="screen_dino")
    ap.add_argument("--tags", nargs="*", default=[], help="MODEL=TAG: feature folder (e.g. dinov3_hplus=dinov3_vith16plus_s2)")
    a = ap.parse_args()
    TAGS.update(dict(x.split("=", 1) for x in a.tags))
    rows = json.loads(PAIRS.read_text())
    train = sorted({q["image"] for q in rows if q["image"] != DEV})
    if len(train) != 60:
        raise SystemExit(f"{len(train)} train images in the pair list")
    res = dict(pairs=str(PAIRS), pairs_sha256=sha_file(PAIRS), n_train_images=len(train), n_bootstrap=NBOOT, seed=SEED,
               threshold_rule="tau = (a+1)-th largest train shadow score, a = floor(0.05 n); different := score > tau",
               clearly_above_zero="95% image-bootstrap interval (tau re-derived per resample) lower end > 0",
               models={m: screen(m, rows, train) for m in a.models})
    out = SEM / a.out_name
    out.mkdir(parents=True, exist_ok=True)
    keep = ("image", "id", "type", "c_relaxed", "c_fail", "lightness", "dev_fail", "sam", "vistas_sep0", "A", "B")
    (out / "scores.json").write_text(json.dumps([{k: q[k] for k in keep} | {f"{m}_d": q[f"{m}_d"] for m in a.models} for q in rows]))
    (out / "results.json").write_text(json.dumps(res, indent=1))
    hist(rows, a.models, out / "hist.png")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
