#!/usr/bin/env python3
"""Corrected linking: the V2 rule with image-ISD chromaticity (variant b of the chromaticity-drift analysis), δχ 0.10
and 0.15, on candidate regions (METRICS.md "Chromaticity drift of same-material regions", optional corrected linking).
ANALYSIS ONLY; TRAIN ONLY. Grader env:

    training/grade.sh tools/chroma_v2b.py predict          # proxy + guard, no files
    training/grade.sh tools/chroma_v2b.py write V          # write the group maps of variant V (only if it qualified)
"""

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402
import region_failure as RF  # noqa: E402
import region_failure_modes as RFM  # noqa: E402
import region_failure_report as RR  # noqa: E402
import chroma_drift as CD  # noqa: E402

VARIANTS = {"v2b_cand_c0.10_a200_g0.7": 0.10, "v2b_cand_c0.15_a200_g0.7": 0.15}
RULE = ("V2 with image-ISD chromaticity: per region, the per-channel median over interior (5 x 5 window of one label) "
        "valid pixels of χ = l − (l·n)n with n the single image ISD (the unit-normalised per-component median of the ISD map "
        "over valid pixels, oriented to a positive sum), l = log max(I, 1); other descriptors as material_linking.describe. "
        "Average linkage on D = dχ / δχ over regions with area ≥ 200 and ≥ 20 interior pixels; adjacent regions whose shared "
        "boundary is ≥ 70 % covered (rag covered / |Γ| mapped to s2) get D = ∞; cut at 1. Candidate regions "
        "(a_cfg3.g_none.r_cand s2, region masks unchanged).")
GM = RF.OUT / "group_maps"


def groups_for(s):
    M_ = RFM.ML()
    ca = RFM.read(RF.SHARED / "bundles" / RF.MAPS["cand"], s)
    img = M_.load_rgb(RFM.C3 / s / "images" / f"{s}.tif")
    isd = M_.load_isd(RFM.C3 / s / "isd" / f"{s}_isd.tiff", img.shape)
    F0 = M_.pixel_fields(img, isd)
    n_img = CD.unit(np.median(isd[F0["valid"]], 0))
    F = M_.pixel_fields(img, np.broadcast_to(n_img, isd.shape).copy())
    D = M_.describe(ca["s2"], F)
    adj = RFM.s2_adjacency(ca["s1"], ca["s2"], ca["rag"])
    out = {v: RFM.apply_lut(ca["s2"], D.labels, RFM.link_groups(M_, D, M_.eligible(D, 200), dchi, 0.7, adj)).astype(np.int32)
           for v, dchi in VARIANTS.items()}
    return ca, D, out, n_img


def one_predict(job):
    import cv2
    cv2.setNumThreads(1)
    s, pairs = job
    ca, _, G, _ = groups_for(s)
    return s, [dict(id=p["id"], **{f"rel_{v}": RF.relation(RF.majority(g, ca["el"], p["A"]), RF.majority(g, ca["el"], p["B"])) for v, g in G.items()})
               for p in pairs]


def jobs():
    by, diff = {}, {}
    for p in RF.load_pairs():
        by.setdefault(p["image"], []).append(dict(id=p["id"], A=p["A"], B=p["B"]))
    for s in RF.train_stems():
        for p in json.loads((CM.METRICS / "annotations" / f"{s}.json").read_text())["pairs"]:
            if p["type"] == "d" and p["material"] == "different":
                by.setdefault(s, []).append(dict(id=p["id"], A=p["A"], B=p["B"]))
                diff[(s, p["id"])] = True
    return by, diff


def cmd_predict(a):
    by, diff = jobs()
    with ProcessPoolExecutor(4) as ex:
        res = dict(ex.map(one_predict, sorted(by.items())))
    rel = {(s, r["id"]): r for s, v in res.items() for r in v}
    P, col, dpass, w, n = RR.load()
    for p in P:
        p.update(rel[(p["image"], p["id"])])
    S = json.loads((GM / "summary.json").read_text())["variants"]
    i213 = [p for p in P if p["kind"] == "i" and p["rel_candlink"] == "different" and p["cross_candlink"] == "other"]
    L = ["# Corrected linking (V2 with image-ISD chromaticity), proxy on 60 train images", "",
         "| variant | accuracy i / m / d (%) | est. Δsplit / Δlong-range vs frozen | vs candlink | m in one group | different-material d in one group (of 40) | 'other'-split i rejoined (of 213) | qualifies |",
         "|---|---|---|---|---|---|---|---|"]
    ref = S["v2_cand_c0.10_a200_g0.7"]
    L.append(f"| v2_cand_c0.10_a200_g0.7 (reference) | {ref['acc']['i']:.1f} / {ref['acc']['m']:.1f} / {ref['acc']['d_R']:.1f} | {ref['ds_fr']:+.2f} / {ref['dl_fr']:+.2f} | "
             f"{ref['ds_cl']:+.2f} / {ref['dl_cl']:+.2f} | {ref['m_same']} | {ref['diffmat_same']} | {ref['i213']} | – |")
    J = {}
    for v in VARIANTS:
        acc = RR.acc(P, v)
        s0, l0 = RR.est(P, "frozen", v, RR_dp(dpass), w)
        s1, l1 = RR.est(P, "candlink", v, dpass, w)
        msame = sum(p["kind"] == "m" and p[f"rel_{v}"] == "same" for p in P)
        dsame = sum(rel[k][f"rel_{v}"] == "same" for k in diff)
        rj = sum(p[f"rel_{v}"] == "same" for p in i213)
        q = bool(l0 < ref["dl_fr"] and s0 <= 0.5)
        J[v] = dict(acc=acc, ds_fr=s0, dl_fr=l0, ds_cl=s1, dl_cl=l1, m_same=msame, diffmat_same=dsame, i213=rj, qualifies=q)
        L.append(f"| {v} | {acc['i']:.1f} / {acc['m']:.1f} / {acc['d_R']:.1f} | {s0:+.2f} / {l0:+.2f} | {s1:+.2f} / {l1:+.2f} | {msame} | {dsame} | {rj} | {'yes' if q else 'no'} |")
    L += ["", f"Qualifies = estimated Δlong-range vs frozen below v2_cand's {ref['dl_fr']:+.2f} and estimated Δsplit vs frozen ≤ +0.5 (registered)."]
    (CD.OUT / "v2b_predict.json").write_text(json.dumps(J, indent=1, default=float))
    (CD.OUT / "v2b_predict.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def RR_dp(d):
    return d


def one_write(job):
    import cv2
    cv2.setNumThreads(1)
    s, v = job
    ca, D, G, n_img = groups_for(s)
    d = GM / v
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{s}.npz", group_ids=G[v], labels=D.labels.astype(np.int64))
    base = RF.SHARED / "bundles" / RF.MAPS["cand"] / f"{s}.npz"
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    rec = dict(stem=s, variant=v, rule=RULE, delta_chi=VARIANTS[v], image_isd=[float(x) for x in n_img], base_bundle=str(base), base_bundle_sha256=sha(base),
               image=str(RFM.C3 / s / "images" / f"{s}.tif"), image_sha256=sha(RFM.C3 / s / "images" / f"{s}.tif"),
               isd=str(RFM.C3 / s / "isd" / f"{s}_isd.tiff"), isd_sha256=sha(RFM.C3 / s / "isd" / f"{s}_isd.tiff"),
               code={p.name: sha(p) for p in (Path(__file__), Path(RFM.__file__), RFM.LINK / "edge_pipeline" / "material_linking.py")})
    (d / f"{s}.json").write_text(json.dumps(rec, indent=1))
    return s, {f"{s}.npz": sha(d / f"{s}.npz"), f"{s}.json": sha(d / f"{s}.json")}


def cmd_write(a):
    J = json.loads((CD.OUT / "v2b_predict.json").read_text())
    if not J[a.variant]["qualifies"]:
        raise SystemExit(f"{a.variant} does not qualify; no maps written")
    with ProcessPoolExecutor(4) as ex:
        res = dict(ex.map(one_write, [(s, a.variant) for s in RF.train_stems()]))
    files = {f: h for s in sorted(res) for f, h in res[s].items()}
    d = GM / a.variant
    (d / "manifest.json").write_text(json.dumps(dict(variant=a.variant, n_images=len(res), files=files), indent=1, sort_keys=True))
    (d / "RULE.md").write_text(f"# {a.variant}\n\n{RULE}\n\nδχ = {VARIANTS[a.variant]}.\n\nRegistered: METRICS.md, \"Chromaticity drift of same-material regions\" "
                               "(optional corrected linking). Train images only; analysis output, not a bundle.\n")
    # read-back check against the prediction
    print(a.variant, "manifest", hashlib.sha256((d / "manifest.json").read_bytes()).hexdigest())


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("predict")
    w = sp.add_parser("write")
    w.add_argument("variant", choices=sorted(VARIANTS))
    a = ap.parse_args()
    cmd_predict(a) if a.cmd == "predict" else cmd_write(a)


if __name__ == "__main__":
    main()
