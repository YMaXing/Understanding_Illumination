#!/usr/bin/env python3
"""Pipeline study: Stage 3 pre-screen at pair level (owner; INFORMATION ONLY; METRICS.md "Addendum: Stage 3 pre-screen at
pair level"). log_chromaticity env:

    illumination_edge/run.sh pipeline_geom_prescreen.py [--workers 4]

Arms c, d, e, f x geometry none / depth / depthfold / full on the 60 train images; the combined weight is the bundles'
(weight_export.shape of the arm's registered R with pipeline_bundles.geometry). Per annotated pair (annotations-v1.1;
i, m, b, s, d) the max of 1 - w within 1 px of the A-B segment. Newly relaxed at rho, dAUC (i vs m), d matched m false
relaxation at the discrete candidate's train i recall (rho 0.5), paired image-bootstrap CIs (2000, rng 0).
"""

import argparse
import json
import multiprocessing
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

import common as C
import continuous_screen as CSN
import m_confusion as MC
import material_trace as MT
import sobel_base_run as SBR

EP = C.CODEBASE / "edge_pipeline"
for p in (EP, EP / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import pipeline_bundles as PB  # noqa: E402
from edge_pipeline import weight_export as WE  # noqa: E402

ARMS = ("c_disc_conf", "d_soft_conf", "e_sobel_cont", "f_cand_ceiling")
BUNDLE = {"c_disc_conf": "c_disc_conf", "d_soft_conf": "d_soft_conf", "e_sobel_cont": "e_sobel_cont", "f_cand_ceiling": None}
GEOMS = ("none", "depth", "depthfold", "full")
TYPES = ("i", "m", "b", "s", "d")
RHOS = (0.10, 0.30, 0.50)
CHECK = ("taiwei_cui_075", "adke_neel_054", "acharya_mrudula_101")
OUT = EP / "outputs" / "pipeline_study" / "geom_prescreen"
B, SEED = 2000, 0


def one(stem):
    cv2.setNumThreads(1)
    meta = json.loads((PB.CANON / stem / "bundle" / f"{stem}.json").read_text())
    R = {a: np.load(PB.OUTW / a / f"{stem}.npz")["R"] for a in ARMS + ("b_disc_cand",)}
    shape = R["c_disc_conf"].shape
    G = {g: PB.geometry(stem, g, meta, shape)[0] for g in GEOMS}
    txt = subprocess.run(["git", "show", f"{SBR.TAG}:metrics/annotations/{stem}.json"], cwd=SBR.ROOT, check=True,
                         capture_output=True, text=True).stdout
    pairs = [p for p in json.loads(txt)["pairs"] if p["type"] in TYPES]
    ones = np.ones(shape, bool)
    bands = [MC.seg_hits(MT.qd(p), ones) for p in pairs]
    pmax = lambda x: np.array([x[b[:, 0], b[:, 1]].max() for b in bands])
    vals, check = {}, {}
    for a in ARMS:
        for g in GEOMS:
            w = WE.shape(R[a], G[g])[0]
            vals[f"{a}|{g}"] = pmax(1.0 - w.astype(np.float64))
            if stem in CHECK and BUNDLE[a]:
                bw = np.load(PB.SHARED / "bundles" / PB.bundle_id(a, g, "frozen") / f"{stem}.npz")["w"]
                check[f"{a}|{g}"] = bool(np.array_equal(bw, w))
    vals["b_disc_cand|none"] = pmax(1.0 - WE.shape(R["b_disc_cand"])[0].astype(np.float64))
    meta_p = [dict(image=stem, id=p["id"], type=p["type"]) for p in pairs]
    return stem, meta_p, vals, check


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    st = PB.split_table()
    train = [s for s, r in st.items() if r["split"] == "train"]
    with ProcessPoolExecutor(min(a.workers, 8), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(one, train))
    meta = [m for _, M, _, _ in res for m in M]
    keys = list(res[0][2])
    V = {k: np.concatenate([r[2][k] for r in res]) for k in keys}
    checks = {s: c for s, _, _, c in res if c}
    img = np.array([m["image"] for m in meta])
    typ = np.array([m["type"] for m in meta])
    grp = np.array(["the38" if st[s]["set"] == "draw54" else "the42" for s in img])
    scopes = {"train": np.ones(len(meta), bool), "the42": grp == "the42", "the38": grp == "the38"}
    out = dict(images=len(res), pairs={t: int((typ == t).sum()) for t in TYPES}, bundle_check=checks,
               bundle_check_all=all(v for c in checks.values() for v in c.values()), scopes={})
    for sc, sel in scopes.items():
        stems = sorted(set(img[sel]))
        ix = {s: i for i, s in enumerate(stems)}
        idx = np.random.default_rng(SEED).integers(0, len(stems), (B, len(stems)))
        cnt = np.stack([np.bincount(r, minlength=len(stems)) for r in idx]).astype(float)
        pi = np.array([ix[s] for s in img[sel]])
        Wb = cnt[:, pi]                                    # (B, n) bootstrap weights per pair
        t_ = typ[sel]
        isel, msel = t_ == "i", t_ == "m"
        xb = V["b_disc_cand|none"][sel]

        def r0_of(w):
            return float((w[isel] * (xb[isel] >= 0.5)).sum() / w[isel].sum())

        def auc(x, w):
            m = isel | msel
            return CSN.weighted_auc(x[m], isel[m], w[None, m] if w.ndim == 1 else w[:, m])

        def mfr(x, w):
            """n/a (nan) when the i recall at any relaxation > 0 is below r0: the matched threshold would be 0."""
            r0 = r0_of(w)
            if (w[isel] * (x[isel] > 0)).sum() / w[isel].sum() < r0:
                return float("nan")
            return CSN.matched_fr(x[isel], w[isel], x[msel], w[msel], r0)
        one_w = np.ones(sel.sum())
        blk = dict(n_images=len(stems), r0=r0_of(one_w), arms={})
        for arm in ARMS:
            base = V[f"{arm}|none"][sel]
            A0 = float(auc(base, one_w)[0])
            M0 = mfr(base, one_w)
            Ab0 = auc(base, Wb)
            Mb0 = np.array([mfr(base, Wb[k]) for k in range(B)])
            e = dict(auc_none=A0, mfr_none=M0, i_recall_above_0=float((base[isel] > 0).mean()), geoms={})
            for g in GEOMS[1:]:
                x = V[f"{arm}|{g}"][sel]
                new = {}
                for rho in RHOS:
                    nr = (x >= rho) & (base < rho)
                    new[f"{rho:.2f}"] = {t: dict(n=int((nr & (t_ == t)).sum()), of=int((t_ == t).sum()),
                                                share=float((nr & (t_ == t)).sum() / max((t_ == t).sum(), 1))) for t in TYPES}
                under = {k: all(v["share"] < 0.01 for v in d.values()) for k, d in new.items()}
                Ab = auc(x, Wb)
                Mb = np.array([mfr(x, Wb[k]) for k in range(B)])
                ci = lambda d: np.percentile(d[np.isfinite(d)], [2.5, 97.5]).tolist() if np.isfinite(d).mean() >= 0.95 else [float("nan")] * 2
                e["geoms"][g] = dict(newly=new, under_1pct=under, flagged=all(under.values()),
                                     d_auc=dict(value=float(auc(x, one_w)[0]) - A0, ci=ci(Ab - Ab0)),
                                     d_mfr=dict(value=mfr(x, one_w) - M0, ci=ci(Mb - Mb0)))
            blk["arms"][arm] = e
        out["scopes"][sc] = blk
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "pair_values.npz", ids=np.array(keys), **{k.replace("|", "__"): v for k, v in V.items()})
    (OUT / "pair_meta.json").write_text(json.dumps(meta))
    (OUT / "results.json").write_text(json.dumps(out, indent=1, default=float))
    L = ["# Stage 3 pre-screen at pair level (information only)", "",
         f"60 train images; pairs per type {out['pairs']}; bundle check (c, d, e; 3 images × 4 options): {out['bundle_check_all']}.",
         "Newly relaxed = relaxation with geometry ≥ ρ and the weight alone < ρ; share of the type's pairs (%).",
         "Matched m false relaxation is n/a when the configuration's i recall at any relaxation > 0 is below r0 (the threshold would be 0).", ""]
    for sc, blk in out["scopes"].items():
        L += [f"## {sc} ({blk['n_images']} images; candidate's i recall r0 = {blk['r0']:.3f})", "",
              "| arm | geometry | ρ | " + " | ".join(f"new {t} (n, %)" for t in TYPES) + " | <1 % every type |",
              "|---|---|---|" + "---|" * len(TYPES) + "---|"]
        for arm, e in blk["arms"].items():
            for g, x in e["geoms"].items():
                for rho, d in x["newly"].items():
                    L.append(f"| {arm} | {g} | {rho} | " + " | ".join(f"{d[t]['n']} ({100 * d[t]['share']:.1f})" for t in TYPES) +
                             f" | {x['under_1pct'][rho]} |")
        L += ["", "| arm | geometry | AUC alone | ΔAUC [95% CI] | m false relax. alone | Δ m false relax. [95% CI] | flagged (all ρ) |",
              "|---|---|---|---|---|---|---|"]
        for arm, e in blk["arms"].items():
            for g, x in e["geoms"].items():
                L.append(f"| {arm} | {g} | {e['auc_none']:.3f} | {x['d_auc']['value']:+.3f} [{x['d_auc']['ci'][0]:+.3f}, {x['d_auc']['ci'][1]:+.3f}] | " +
                         (f"{e['mfr_none']:.3f}" if np.isfinite(e['mfr_none']) else f"n/a (i recall > 0: {e['i_recall_above_0']:.3f})") + " | " +
                         (f"{x['d_mfr']['value']:+.3f} [{x['d_mfr']['ci'][0]:+.3f}, {x['d_mfr']['ci'][1]:+.3f}]" if np.isfinite(x['d_mfr']['value']) and np.isfinite(x['d_mfr']['ci'][0]) else "n/a") + f" | {x['flagged']} |")
        L.append("")
    (OUT / "tables.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
