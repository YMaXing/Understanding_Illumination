#!/usr/bin/env python3
"""Phase 8p (parallel; CPU only; no decomposition): colour identifiability of lightness-like material edges on the hard
slice. Definitions: METRICS.md "Phase 8p (parallel)". Outputs under outputs/phase8p/.

    edge_pipeline/run_cpu.sh tools/phase8p.py feat [--workers 12]   # label-free: per-image S, n, σ_n; per-contour scores
    edge_pipeline/run_cpu.sh tools/phase8p.py smoke                 # step 1: the 3 images with the most labelled contours
    edge_pipeline/run_cpu.sh tools/phase8p.py images                # step 2: per-image distributions (no labels)
    edge_pipeline/run_cpu.sh tools/phase8p.py run                   # steps 3-6: curve check, resolvable, AUCs, crops
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase8b_regions import labels as pair_labels, pool  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline import colour_8p as CP  # noqa: E402
from edge_pipeline.hashing import file_sha256  # noqa: E402

OUT = SRC.OUT / "phase8p"
FEAT = OUT / "features"
F8O = SRC.OUT / "phase8o" / "features"
CS8F = SRC.OUT / "phase8f" / "cscores"
CS8J = SRC.OUT / "phase8j" / "cscores"
LABELS = SRC.OUT / "phase8j" / "annotation_queue" / "labels_yueren_2026-11-30.csv"
LABELS_SHA = "58fb7298cc67d36deccef8fe7a8944a0a76a6394f2d31dbacd9c9b50ec2dae03"
Q_HALF = 4
NEW = ("m_sector", "m_chord", "abs_z_c", "combined")
BASE = ("frozen", "s8j", "theta", "dperp")
REF = ("theta_8o",)
ALL_SCORES = NEW + BASE
DEG = 180.0 / np.pi


def box(p, valid, r, c, h):
    H, W = valid.shape
    r0, r1, c0, c1 = max(r - h, 0), min(r + h + 1, H), max(c - h, 0), min(c + h + 1, W)
    return p[r0:r1, c0:c1][valid[r0:r1, c0:c1]]


# ---------------------------------------------------------------- label-free features
def side_points(stem, H, W):
    """[(contour, point r, c, dark r, c, bright r, c, darkening)] from the Q2 cache."""
    from edge_pipeline import regions_v4 as R4
    P = R4.load_rho(stem)["pts"]
    out = []
    for r0, c0, s, cid, dr, dc in zip(P["pr"], P["pc"], P["depth"], P["contour"], P["dark_r"], P["dark_c"]):
        br, bc = int(np.clip(2 * r0 - dr, 0, H - 1)), int(np.clip(2 * c0 - dc, 0, W - 1))
        out.append((int(cid), int(r0), int(c0), int(dr), int(dc), br, bc, bool(s < 0)))
    return out


def _feat_one(job):
    import cv2
    cv2.setNumThreads(1)
    SRC.ie_path()
    import common as C
    from edge_pipeline import adapters as AD
    from edge_pipeline import cues as CU
    setname, stem, pairs = job
    ev, _, _ = AD.load(setname, stem)
    img = C.load_rgb(AD.image_inputs(setname, stem)["image"])
    p, valid = C.log_rgb(img), C.valid_mask(img)
    H, W = valid.shape
    usable, n_i = [], 0
    for pr in pairs:
        if pr["type"] != "i":
            continue
        n_i += 1
        q = pr["q"]
        ar, ac, br, bc = (int(round(float(q[k]))) for k in ("a_row", "a_col", "b_row", "b_col"))
        A, B = box(p, valid, ar, ac, int(q["half_a"])), box(p, valid, br, bc, int(q["half_b"]))
        if len(A) and len(B):
            usable.append(CP.orient_pair(A, B))
    ip = CP.image_params(usable)
    ip["n_i_pairs"] = n_i
    if ip["n"] is not None:
        ip |= CP.image_angles(np.array(ip["n"]), None if ip["S"] is None else np.array(ip["S"]))
    lab, ids = CU.contours(ev.get("step.raw"))
    acc = {}
    for cid, r0, c0, dr, dc, br, bc, dk in side_points(stem, H, W):
        D, B = box(p, valid, dr, dc, Q_HALF), box(p, valid, br, bc, Q_HALF)
        a = acc.setdefault(cid, dict(B=[], D=[], n_pts=0, n_dark=0))
        if len(D) and len(B):
            a["B"].append(B)
            a["D"].append(D)
            a["n_pts"] += 1
            a["n_dark"] += int(dk)
    out = {}
    for cid in ids:
        cid = int(cid)
        a = acc.get(cid)
        rec = dict(n_pts=0, n_dark_pts=0)
        if a is None or a["n_pts"] == 0:
            out[cid] = rec | dict(reason="no_sides")
            continue
        B, D = np.concatenate(a["B"]), np.concatenate(a["D"])
        delta = B.mean(0) - D.mean(0)
        swapped = bool(delta.mean() < 0)
        if swapped:
            B, D, delta = D, B, -delta
        nb, nd = len(B), len(D)
        rec |= dict(n_pts=a["n_pts"], n_dark_pts=a["n_dark"], n_b=nb, n_d=nd, swapped=swapped, delta=delta.tolist(), dark_mean=D.mean(0).tolist())
        if nb < 2 or nd < 2:
            out[cid] = rec | dict(reason="few_px")
            continue
        var = B.var(0, ddof=1) / nb + D.var(0, ddof=1) / nd
        rec["var"] = var.tolist()
        if ip["n"] is None:
            out[cid] = rec | dict(reason="no_n")
            continue
        sc = CP.contour_scores(delta, var, dict(n=ip["n"], S=ip["S"], sigma_n=ip["sigma_n"], phi_lit=ip.get("phi_lit"), N=ip["N"]))
        out[cid] = rec | sc | dict(reason="ok" if ip["S"] is not None else "no_S")
    FEAT.mkdir(parents=True, exist_ok=True)
    (FEAT / f"{stem}.json").write_text(json.dumps(dict(set=setname, stem=stem, split=SRC.split_of(stem), image=ip,
                                                       contours={str(k): v for k, v in out.items()}), default=float))
    return dict(stem=stem, n=len(out), ok=sum(v["reason"] == "ok" for v in out.values()), n_pairs=ip["n_pairs"])


def cmd_feat(a):
    T = pair_labels()
    res = pool(_feat_one, [(s, st, T[(s, st)]) for s, st in SRC.jobs_42() + SRC.jobs_38()], a.workers)
    man = {r["stem"]: file_sha256(FEAT / f"{r['stem']}.json") for r in sorted(res, key=lambda r: r["stem"])}
    (FEAT / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(dict(images=len(res), contours=sum(r["n"] for r in res), ok=sum(r["ok"] for r in res),
                          no_pairs=[r["stem"] for r in res if r["n_pairs"] == 0],
                          manifest_sha256=file_sha256(FEAT / "manifest.json")), indent=1))


# ---------------------------------------------------------------- loading
def load_feat():
    man = json.loads((FEAT / "manifest.json").read_text())
    F = {}
    for st, sha in man.items():
        if file_sha256(FEAT / f"{st}.json") != sha:
            raise SystemExit(f"{st}: feature file differs from its manifest")
        x = json.loads((FEAT / f"{st}.json").read_text())
        x["c"] = {int(k): v for k, v in x.pop("contours").items()}
        x["grp"] = "38" if x["set"] == SRC.FRESH_SET else "42"
        F[st] = x
    return F


def read_labels():
    if file_sha256(LABELS) != LABELS_SHA:
        raise SystemExit("labels file differs from the registered SHA-256")
    with open(LABELS, newline="") as f:
        return [dict(stem=r["stem"], cid=int(r["contour_id"]), label=r["label"]) for r in csv.DictReader(f)]


def logits(d, stem):
    with np.load(d / f"{stem}.npz") as z:
        return dict(zip(z["ids"].tolist(), z["logit"].tolist()))


def labelled_rows(F):
    """The 200 labelled contours with every score, clutter bins and the evaluated flag."""
    Lb = read_labels()
    o8 = {}
    for st in {r["stem"] for r in Lb}:
        o8[st] = {int(k): v for k, v in json.loads((F8O / f"{st}.json").read_text())["contours"].items()}
    tr_cl = []
    for st, x in F.items():
        if x["split"] == "train":
            tr_cl += [v["clutter"] for v in json.loads((F8O / f"{st}.json").read_text())["contours"].values() if np.isfinite(v["clutter"])]
    cl = np.array([o8[r["stem"]][r["cid"]]["clutter"] for r in Lb])
    cuts = dict(primary=float(np.percentile(cl, 90)), secondary=float(np.percentile(tr_cl, 90)))
    LF, LJ = {}, {}
    rows = []
    for r in Lb:
        st, cid = r["stem"], r["cid"]
        if F[st]["split"] != "train":
            raise SystemExit("a labelled contour is not on a train image")
        LF.setdefault(st, logits(CS8F, st))
        LJ.setdefault(st, logits(CS8J, st))
        v = F[st]["c"][cid]
        im = F[st]["image"]
        cl_ = o8[st][cid]["clutter"]
        row = dict(stem=st, cid=cid, label=r["label"], grp=F[st]["grp"], reason=v["reason"], clutter=cl_,
                   cluttered=bool(cl_ >= cuts["primary"] and cl_ > 0), cluttered_secondary=bool(cl_ >= cuts["secondary"] and cl_ > 0),
                   alpha_deg=im.get("alpha", float("nan")) * DEG, frozen=LF[st].get(cid, float("nan")), s8j=LJ[st].get(cid, float("nan")),
                   theta_8o=o8[st][cid].get("theta", float("nan")))
        for k in ("psi", "sigma_psi", "se_psi", "phi_chord", "gamma_star", "c", "z_c", "depth_frac") + NEW + ("theta", "dperp"):
            row[k] = v.get(k, float("nan"))
        row["phi_lit"], row["phi_umbra"] = im.get("phi_lit", float("nan")), im.get("phi_umbra", float("nan"))
        row["delta"] = v.get("delta")
        row["dark_logI"] = float(np.mean(v["dark_mean"])) if v.get("dark_mean") is not None else float("nan")
        row["evaluated"] = row["label"] in ("material", "shadow") and all(np.isfinite(row[k]) for k in ALL_SCORES)
        rows.append(row)
    return rows, cuts


# ---------------------------------------------------------------- statistics
def auc_ci(rows, key, level=90):
    from edge_pipeline import cues as CU
    from edge_pipeline import harness as HA
    rows = [r for r in rows if r["label"] in ("material", "shadow")]
    stems = sorted({r["stem"] for r in rows})
    ix = {s: i for i, s in enumerate(stems)}
    pos = np.array([(ix[r["stem"]], r[key]) for r in rows if r["label"] == "material"]).reshape(-1, 2)
    neg = np.array([(ix[r["stem"]], r[key]) for r in rows if r["label"] == "shadow"]).reshape(-1, 2)
    if not len(pos) or not len(neg):
        return dict(value=float("nan"), ci=[float("nan")] * 2, n_pos=len(pos), n_neg=len(neg), n_img=len(stems))
    v = CU.auc(pos[:, 1], neg[:, 1])
    bs = []
    for row in HA.boot_index(len(stems)):
        c = np.bincount(row, minlength=len(stems))
        wp, wn = c[pos[:, 0].astype(int)], c[neg[:, 0].astype(int)]
        if wp.sum() and wn.sum():
            bs.append(CU.auc(pos[:, 1], neg[:, 1], wp, wn))
    q = (100 - level) / 2
    return dict(value=v, ci=np.percentile(bs, [q, 100 - q]).tolist(), n_pos=len(pos), n_neg=len(neg), n_img=len(stems))


def diff_ci(rows, ka, kb, level=90):
    """AUC(ka) − AUC(kb) on the same contours, paired image bootstrap."""
    from edge_pipeline import cues as CU
    from edge_pipeline import harness as HA
    rows = [r for r in rows if r["label"] in ("material", "shadow")]
    stems = sorted({r["stem"] for r in rows})
    ix = {s: i for i, s in enumerate(stems)}
    P = [r for r in rows if r["label"] == "material"]
    N = [r for r in rows if r["label"] == "shadow"]
    if not P or not N:
        return dict(value=float("nan"), ci=[float("nan")] * 2)
    pi, ni = np.array([ix[r["stem"]] for r in P]), np.array([ix[r["stem"]] for r in N])
    pa, na = np.array([r[ka] for r in P]), np.array([r[ka] for r in N])
    pb, nb = np.array([r[kb] for r in P]), np.array([r[kb] for r in N])
    v = CU.auc(pa, na) - CU.auc(pb, nb)
    bs = []
    for row in HA.boot_index(len(stems)):
        c = np.bincount(row, minlength=len(stems))
        wp, wn = c[pi], c[ni]
        if wp.sum() and wn.sum():
            bs.append(CU.auc(pa, na, wp, wn) - CU.auc(pb, nb, wp, wn))
    q = (100 - level) / 2
    return dict(value=v, ci=np.percentile(bs, [q, 100 - q]).tolist())


def spearman(a, b):
    from scipy.stats import spearmanr
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    return dict(rho=float(spearmanr(a[ok], b[ok]).statistic) if ok.sum() > 2 else float("nan"), n=int(ok.sum()))


def qs(x):
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    if not len(x):
        return dict(n=0)
    return dict(n=int(len(x)), min=float(x.min()), p10=float(np.percentile(x, 10)), p25=float(np.percentile(x, 25)),
                median=float(np.median(x)), p75=float(np.percentile(x, 75)), p90=float(np.percentile(x, 90)), max=float(x.max()),
                mean=float(x.mean()))


# ---------------------------------------------------------------- step 1: smoke test
def cmd_smoke(a):
    """Step 1. Tables to stdout and smoke/smoke.json (with the plane coordinates); the figure is drawn by
    tools/phase8p_plot.py (matplotlib is not in the metrics env)."""
    F = load_feat()
    rows, _ = labelled_rows(F)
    cnt = {}
    for r in rows:
        cnt[r["stem"]] = cnt.get(r["stem"], 0) + 1
    top = sorted(cnt, key=lambda s: (-cnt[s], s))[:3]
    (OUT / "smoke").mkdir(parents=True, exist_ok=True)
    rep = {}
    for st in top:
        im = F[st]["image"]
        g, e, c = CP.basis(np.array(im["n"]))
        R = [r for r in rows if r["stem"] == st]
        rep[st] = dict(image={k: im.get(k) for k in ("n_i_pairs", "n_pairs", "n_pairs_nonpositive", "N", "N_sd", "S", "S_sd", "n", "sigma_n", "sigma_n_kind")}
                       | {k + "_deg": im.get(k, float("nan")) * DEG for k in ("alpha", "phi_lit", "phi_umbra", "oop_lit", "oop_umbra")},
                       contours=[{k: r[k] for k in ("cid", "label", "reason", "delta", "psi", "phi_lit", "phi_chord", "gamma_star", "c", "z_c",
                                                    "sigma_psi", "m_sector", "m_chord", "combined", "clutter", "cluttered")} for r in R])
        P = dict(N_ge=[float(np.array(im["N"]) @ g), float(np.array(im["N"]) @ e)],
                 steps=[dict(label=r["label"], ge=[float(np.array(r["delta"]) @ g), float(np.array(r["delta"]) @ e)]) for r in R if r["delta"] is not None])
        if im.get("S") is not None:
            S = np.array(im["S"])
            curve = -CP.s_curve(np.linspace(0, 1, 201), S)
            P["curve_ge"] = np.c_[curve @ g, curve @ e].tolist()
            P["lit_tangent_ge"] = [float(CP.unit(1 / (1 + S)) @ g), float(CP.unit(1 / (1 + S)) @ e)]
            P["umbra_tangent_ge"] = [float(CP.unit(1 / S) @ g), float(CP.unit(1 / S) @ e)]
        rep[st]["plot"] = P
    (OUT / "smoke" / "smoke.json").write_text(json.dumps(rep, indent=1, default=float))
    for st in top:
        x = rep[st]["image"]
        print(f"\n== {st}: {cnt[st]} labelled; i pairs {x['n_i_pairs']} (usable {x['n_pairs']}, non-positive {x['n_pairs_nonpositive']}); "
              f"N {np.round(x['N'], 3)} sd {np.round(x['N_sd'], 3)}; S {np.round(x['S'], 3) if x['S'] else None}; "
              f"α {x['alpha_deg']:.2f}° φ_lit {x['phi_lit_deg']:.2f}° φ_umbra {x['phi_umbra_deg']:.2f}° oop {x['oop_lit_deg']:.2f}/{x['oop_umbra_deg']:.2f}°; "
              f"σ_n {x['sigma_n'] * DEG:.2f}° ({x['sigma_n_kind']})")
        print("  cid    label     reason  Δ(R,G,B)                 ψ°      φ_lit°  φ_chord° γ*     c       z_c    m_sec  comb")
        for r in rep[st]["contours"]:
            d = "None" if r["delta"] is None else " ".join(f"{v:+.3f}" for v in r["delta"])
            print(f"  {r['cid']:<6} {r['label']:<9} {r['reason']:<7} {d:<24} {r['psi'] * DEG:+7.2f} {r['phi_lit'] * DEG:7.2f} "
                  f"{r['phi_chord'] * DEG:8.2f} {r['gamma_star']:.3f} {r['c']:+.4f} {r['z_c']:+6.2f} {r['m_sector']:+6.2f} {r['combined']:6.2f}")


# ---------------------------------------------------------------- step 2: images (no labels)
def images_table(F):
    out = {}
    for grp in ("42", "38", "all"):
        X = [x["image"] for x in F.values() if grp == "all" or x["grp"] == grp]
        out[grp] = dict(n_images=len(X), no_pairs=sum(x["n_pairs"] == 0 for x in X), no_S=sum(x["n_pairs"] > 0 and x["S"] is None for x in X),
                        one_pair=sum(x["n_pairs"] == 1 for x in X),
                        **{k: qs([x.get(k, float("nan")) * DEG for x in X]) for k in ("alpha", "phi_lit", "phi_umbra", "sigma_n", "oop_lit", "oop_umbra")},
                        gap_lit=qs([(x.get("alpha", np.nan) - x.get("phi_lit", np.nan)) * DEG for x in X]),
                        alpha_lt5=sum(x.get("alpha", np.nan) * DEG < 5 for x in X),
                        n_pairs=qs([x["n_pairs"] for x in X]))
    return out


def cmd_images(a):
    F = load_feat()
    T = images_table(F)
    (OUT / "images.json").write_text(json.dumps(T, indent=1, default=float))
    print(json.dumps(T, indent=1, default=float))


# ---------------------------------------------------------------- steps 3-6
def curve_check(rows):
    S = [r for r in rows if r["label"] == "shadow" and r["reason"] == "ok"]
    inside = [r["phi_lit"] - 2 * r["sigma_psi"] <= r["psi"] <= r["phi_umbra"] + 2 * r["sigma_psi"] for r in S]
    out = dict(n_shadow_ok=len(S), spearman_psi_depth=spearman([r["psi"] for r in S], [r["depth_frac"] for r in S]),
               frac_in_sector=float(np.mean(inside)) if S else float("nan"), n_in_sector=int(sum(inside)),
               below_sector=int(sum(r["psi"] < r["phi_lit"] - 2 * r["sigma_psi"] for r in S)),
               above_sector=int(sum(r["psi"] > r["phi_umbra"] + 2 * r["sigma_psi"] for r in S)),
               sd_z_c=float(np.std([r["z_c"] for r in S], ddof=1)), mean_z_c=float(np.mean([r["z_c"] for r in S])),
               sd_m_chord=float(np.std([r["m_chord"] for r in S], ddof=1)), mean_m_chord=float(np.mean([r["m_chord"] for r in S])),
               median_sigma_psi_deg=float(np.median([r["sigma_psi"] for r in S]) * DEG),
               median_se_psi_deg=float(np.median([r["se_psi"] for r in S]) * DEG))
    for g in ("42", "38"):
        Sg = [r for r in S if r["grp"] == g]
        out[g] = dict(n=len(Sg), spearman=spearman([r["psi"] for r in Sg], [r["depth_frac"] for r in Sg]),
                      sd_z_c=float(np.std([r["z_c"] for r in Sg], ddof=1)) if len(Sg) > 1 else float("nan"),
                      sd_m_chord=float(np.std([r["m_chord"] for r in Sg], ddof=1)) if len(Sg) > 1 else float("nan"))
    return out


def resolvable(rows):
    M = [r for r in rows if r["label"] == "material" and r["reason"] == "ok"]

    def fr(sel):
        X = [r for r in M if sel(r)]
        return dict(n=len(X), resolvable=int(sum(r["combined"] >= 2 for r in X)),
                    frac=float(np.mean([r["combined"] >= 2 for r in X])) if X else float("nan"),
                    by_zc=int(sum(r["abs_z_c"] >= 2 for r in X)), by_sector=int(sum(r["m_sector"] >= 2 for r in X)))
    out = {"all": fr(lambda r: True)}
    for cl in (False, True):
        for g in ("42", "38", None):
            out[f"{'cluttered' if cl else 'not cluttered'} / {g or 'both groups'}"] = fr(lambda r, cl=cl, g=g: r["cluttered"] == cl and (g is None or r["grp"] == g))
    out["alpha < 5°"] = fr(lambda r: r["alpha_deg"] < 5)
    out["alpha ≥ 5°"] = fr(lambda r: r["alpha_deg"] >= 5)
    sh = [r for r in rows if r["label"] == "shadow" and r["reason"] == "ok"]
    out["shadow (reference)"] = dict(n=len(sh), resolvable=int(sum(r["combined"] >= 2 for r in sh)),
                                     frac=float(np.mean([r["combined"] >= 2 for r in sh])) if sh else float("nan"))
    return out


def spearman_ci(X, ka, kb, level=90):
    """Spearman of X[ka] vs X[kb] with an image-clustered bootstrap CI (harness.boot_index, percentile)."""
    from scipy.stats import spearmanr
    from edge_pipeline import harness as HA
    X = [r for r in X if np.isfinite(r[ka]) and np.isfinite(r[kb])]
    stems = sorted({r["stem"] for r in X})
    if len(X) < 3:
        return dict(rho=float("nan"), ci=[float("nan")] * 2, n=len(X), n_img=len(stems))
    ix = np.array([stems.index(r["stem"]) for r in X])
    a, b = np.array([r[ka] for r in X]), np.array([r[kb] for r in X])
    v = float(spearmanr(a, b).statistic)
    bs = []
    for row in HA.boot_index(len(stems)):
        sel = np.concatenate([np.flatnonzero(ix == i) for i in row])
        if len(sel) >= 3 and np.ptp(a[sel]) > 0 and np.ptp(b[sel]) > 0:
            bs.append(spearmanr(a[sel], b[sel]).statistic)
    q = (100 - level) / 2
    return dict(rho=v, ci=np.percentile(bs, [q, 100 - q]).tolist(), n=len(X), n_img=len(stems))


def amendment1(rows):
    M = [r for r in rows if r["label"] == "material" and r["reason"] == "ok"]
    sub = {"pooled": lambda r: True, "not cluttered": lambda r: not r["cluttered"], "cluttered": lambda r: r["cluttered"],
           "the 42": lambda r: r["grp"] == "42", "the 38": lambda r: r["grp"] == "38"}
    return {k: spearman_ci([r for r in M if f(r)], "psi", "dark_logI") for k, f in sub.items()}


SUBSETS = {
    "pooled": lambda r: True,
    "not cluttered": lambda r: not r["cluttered"],
    "cluttered": lambda r: r["cluttered"],
    "not cluttered (secondary)": lambda r: not r["cluttered_secondary"],
    "the 42": lambda r: r["grp"] == "42",
    "the 38": lambda r: r["grp"] == "38",
    "not cluttered, the 42": lambda r: not r["cluttered"] and r["grp"] == "42",
    "not cluttered, the 38": lambda r: not r["cluttered"] and r["grp"] == "38",
    "alpha < 5°": lambda r: r["alpha_deg"] < 5,
    "alpha ≥ 5°": lambda r: r["alpha_deg"] >= 5,
}


def auc_tables(E):
    T = {}
    for nm, sel in SUBSETS.items():
        X = [r for r in E if sel(r)]
        T[nm] = {k: auc_ci(X, k) for k in ALL_SCORES}
        Y = [r for r in X if np.isfinite(r["theta_8o"])]
        T[nm]["theta_8o"] = auc_ci(Y, "theta_8o") | dict(note="on its defined subset")
    return T


def verdict(E, T):
    nc = [r for r in E if not r["cluttered"]]
    best = max(NEW, key=lambda k: T["not cluttered"][k]["value"])
    a = T["not cluttered"][best]
    g = diff_ci(nc, best, "theta")
    g42 = diff_ci([r for r in nc if r["grp"] == "42"], best, "theta")
    g38 = diff_ci([r for r in nc if r["grp"] == "38"], best, "theta")
    cond = dict(auc_ge_065=a["value"] >= 0.65, lower90_gt_055=a["ci"][0] > 0.55, beats_theta_by_005=g["value"] >= 0.05,
                same_sign_42_38=g42["value"] > 0 and g38["value"] > 0)
    return dict(best=best, auc=a, gain_vs_theta=g, gain_42=g42, gain_38=g38, conditions=cond,
                verdict="COLOUR WORTH MORE WORK" if all(cond.values()) else "COLOUR AT CEILING",
                all_new_vs_theta={k: diff_ci(nc, k, "theta") for k in NEW})


def crops(E):
    import cv2
    SRC.ie_path()
    import common as C
    from edge_pipeline import adapters as AD
    from edge_pipeline import cues as CU
    d = OUT / "crops"
    d.mkdir(parents=True, exist_ok=True)
    pick = []
    for lb in ("material", "shadow"):
        X = sorted([r for r in E if r["label"] == lb], key=lambda r: (-r["combined"], r["stem"], r["cid"]))[:5]
        pick += [(lb, i + 1, r) for i, r in enumerate(X)]
    F = load_feat()
    files = {}
    for lb, k, r in pick:
        st, cid = r["stem"], r["cid"]
        setname = F[st]["set"]
        ev, _, _ = AD.load(setname, st)
        img = C.load_rgb(AD.image_inputs(setname, st)["image"]).astype(np.float64)
        lab, _ = CU.contours(ev.get("step.raw"))
        H, W = lab.shape
        rr, cc = np.nonzero(lab == cid)
        m = 40
        r0, r1, c0, c1 = max(rr.min() - m, 0), min(rr.max() + m + 1, H), max(cc.min() - m, 0), min(cc.max() + m + 1, W)
        hi = np.percentile(img[img > 0], 99.5)
        disp = np.clip(img / hi, 0, 1) ** (1 / 2.2)
        crop = (disp[r0:r1, c0:c1] * 255).astype(np.uint8)[..., ::-1].copy()
        s = max(1, int(np.ceil(360 / max(crop.shape[:2]))))
        crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
        left = crop.copy()
        for q in side_points(st, H, W):
            if q[0] != cid:
                continue
            _, pr, pc, dr, dc, br, bc, _ = q
            for (y, x), colr in (((br, bc), (0, 220, 255)), ((dr, dc), (255, 200, 0))):
                y0, x0 = (y - Q_HALF - r0) * s, (x - Q_HALF - c0) * s
                cv2.rectangle(crop, (x0, y0), (x0 + (2 * Q_HALF + 1) * s - 1, y0 + (2 * Q_HALF + 1) * s - 1), colr, 1)
        for y, x in zip(rr, cc):
            cv2.rectangle(crop, ((x - c0) * s, (y - r0) * s), ((x - c0) * s + s - 1, (y - r0) * s + s - 1), (0, 0, 255), -1)
        pad = np.full((crop.shape[0], 6, 3), 255, np.uint8)
        im2 = np.concatenate([left, pad, crop], 1)
        head = np.full((40, im2.shape[1], 3), 255, np.uint8)
        t1 = f"{lb} #{k}: {st} c{cid} ({r['grp']})  combined {r['combined']:.2f}  |z_c| {r['abs_z_c']:.2f}  m_sector {r['m_sector']:.2f}"
        t2 = f"psi {r['psi'] * DEG:+.1f}  phi_lit {r['phi_lit'] * DEG:.1f}  phi_umbra {r['phi_umbra'] * DEG:.1f}  sigma_psi {r['sigma_psi'] * DEG:.1f} deg; bright=yellow dark=blue"
        cv2.putText(head, t1, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(head, t2, (4, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        fn = d / f"{lb}_{k}_{st}_c{cid}.png"
        cv2.imwrite(str(fn), np.concatenate([head, im2], 0))
        files[fn.name] = file_sha256(fn)
    return files, [dict(label=lb, rank=k, stem=r["stem"], cid=r["cid"], combined=r["combined"]) for lb, k, r in pick]


def cmd_run(a):
    F = load_feat()
    rows, cuts = labelled_rows(F)
    E = [r for r in rows if r["evaluated"]]
    cnt = {}
    for r in rows:
        key = (r["label"], "not compared" if r["label"] not in ("material", "shadow") else "evaluated" if r["evaluated"] else r["reason"] if r["reason"] != "ok" else "score missing")
        cnt[f"{key[0]} / {key[1]}"] = cnt.get(f"{key[0]} / {key[1]}", 0) + 1
    T = auc_tables(E)
    V = verdict(E, T)
    R = dict(cuts=cuts, counts=cnt, n_evaluated=dict(material=sum(r["label"] == "material" for r in E), shadow=sum(r["label"] == "shadow" for r in E),
                                                    images=len({r["stem"] for r in E})),
             other_labels={lb: dict(n=sum(r["label"] == lb for r in rows), resolvable=int(sum(r["label"] == lb and r["reason"] == "ok" and r["combined"] >= 2 for r in rows)),
                                    n_ok=int(sum(r["label"] == lb and r["reason"] == "ok" for r in rows))) for lb in ("both", "unsure")},
             images=images_table(F), curve=curve_check(rows), amendment1=amendment1(rows), resolvable=resolvable(rows), auc=T, verdict=V)
    files, picked = crops(E)
    R["crops"], R["crop_sha256"] = picked, files
    with open(OUT / "labelled.csv", "w", newline="") as f:
        keys = [k for k in rows[0] if k != "delta"] + ["delta"]
        w = csv.DictWriter(f, keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(r[k]) if k == "delta" else r[k]) for k in keys})
    (OUT / "results.json").write_text(json.dumps(R, indent=1, default=float))
    (OUT / "results.md").write_text(render(R))
    print(render(R))
    print(json.dumps({k: file_sha256(OUT / k) for k in ("results.json", "results.md", "labelled.csv")}, indent=1))


def f3(d):
    return f"{d['value']:.3f} [{d['ci'][0]:.3f}, {d['ci'][1]:.3f}]"


def render(R):
    L = ["# Phase 8p: colour identifiability of lightness-like material edges on the hard slice", "",
         f"Evaluated (material / shadow with every score defined): {R['n_evaluated']['material']} material, {R['n_evaluated']['shadow']} shadow, "
         f"{R['n_evaluated']['images']} images. Clutter cut (primary, over the 200): {R['cuts']['primary']:.4f}; secondary: {R['cuts']['secondary']:.4f}.", "",
         "Label / status counts: " + "; ".join(f"{k} {v}" for k, v in sorted(R["counts"].items())), "",
         "Both / unsure (never in an AUC): " + "; ".join(f"{k} {v['n']} (scored {v['n_ok']}, resolvable {v['resolvable']})" for k, v in R["other_labels"].items()), "",
         "## Table 2: per-image angles (degrees; all 80, no labels)", "",
         "| Group | Quantity | n | min | p10 | median | p90 | max |", "|---|---|---|---|---|---|---|---|"]
    for g, x in R["images"].items():
        for k in ("alpha", "phi_lit", "phi_umbra", "gap_lit", "sigma_n", "oop_lit", "oop_umbra"):
            q = x[k]
            if q["n"]:
                L.append(f"| {g} | {k} | {q['n']} | {q['min']:.2f} | {q['p10']:.2f} | {q['median']:.2f} | {q['p90']:.2f} | {q['max']:.2f} |")
        L.append(f"| {g} | images: no pairs / no S / one pair / α < 5° | {x['n_images']} | {x['no_pairs']} / {x['no_S']} / {x['one_pair']} / {x['alpha_lt5']} | | | | |")
    c = R["curve"]
    L += ["", "## Table 3: curve check on labelled shadows", "",
          f"- n = {c['n_shadow_ok']}; Spearman ψ vs depth fraction {c['spearman_psi_depth']['rho']:+.3f} (the 42 {c['42']['spearman']['rho']:+.3f}, n {c['42']['n']}; the 38 {c['38']['spearman']['rho']:+.3f}, n {c['38']['n']})",
          f"- inside [φ_lit − 2σ_ψ, φ_umbra + 2σ_ψ]: {c['n_in_sector']}/{c['n_shadow_ok']} = {c['frac_in_sector']:.3f} (below {c['below_sector']}, above {c['above_sector']})",
          f"- z_c on shadows: mean {c['mean_z_c']:+.2f}, SD {c['sd_z_c']:.2f}; m_chord: mean {c['mean_m_chord']:+.2f}, SD {c['sd_m_chord']:.2f}",
          f"- median σ_ψ {c['median_sigma_psi_deg']:.2f}°, median se_ψ {c['median_se_psi_deg']:.2f}°",
          "", "## Amendment 1: Spearman of ψ vs dark-side mean log intensity, labelled material contours (prediction: negative)", "",
          "| Subset | n (images) | Spearman [90% CI] |", "|---|---|---|"]
    L += [f"| {k} | {v['n']} ({v['n_img']}) | {v['rho']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] |" for k, v in R["amendment1"].items()]
    L += ["", "## Table 4: resolvable fraction (combined ≥ 2) of labelled material contours", "",
          "| Subset | n | resolvable | fraction | by |z_c| ≥ 2 | by m_sector ≥ 2 |", "|---|---|---|---|---|---|"]
    for k, v in R["resolvable"].items():
        L.append(f"| {k} | {v['n']} | {v['resolvable']} | {v['frac']:.3f} | {v.get('by_zc', '')} | {v.get('by_sector', '')} |")
    L += ["", "## Table 5: AUC, material vs shadow (image-clustered bootstrap 90% CI)", "",
          "| Subset | n mat / sh | " + " | ".join(ALL_SCORES + REF) + " |", "|---|---|" + "---|" * (len(ALL_SCORES) + len(REF))]
    for nm, t in R["auc"].items():
        k0 = t[ALL_SCORES[0]]
        L.append(f"| {nm} | {k0['n_pos']} / {k0['n_neg']} | " + " | ".join(f3(t[k]) for k in ALL_SCORES + REF) + " |")
    V = R["verdict"]
    L += ["", "## Verdict", "",
          f"- best new score on non-clutter: **{V['best']}**, AUC {f3(V['auc'])}",
          f"- gain over θ: {V['gain_vs_theta']['value']:+.3f} [{V['gain_vs_theta']['ci'][0]:+.3f}, {V['gain_vs_theta']['ci'][1]:+.3f}]; "
          f"the 42 {V['gain_42']['value']:+.3f}; the 38 {V['gain_38']['value']:+.3f}",
          "- all new scores vs θ (non-clutter): " + "; ".join(f"{k} {v['value']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]" for k, v in V["all_new_vs_theta"].items()),
          "- conditions: " + ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in V["conditions"].items()),
          f"- **{V['verdict']}**", "", "## Crops", ""]
    L += [f"- {c['label']} #{c['rank']}: {c['stem']} c{c['cid']}, combined {c['combined']:.2f}" for c in R["crops"]]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("feat")
    f.add_argument("--workers", type=int, default=12)
    sp.add_parser("smoke")
    sp.add_parser("images")
    sp.add_parser("run")
    a = ap.parse_args()
    dict(feat=cmd_feat, smoke=cmd_smoke, images=cmd_images, run=cmd_run)[a.cmd](a)


if __name__ == "__main__":
    main()
