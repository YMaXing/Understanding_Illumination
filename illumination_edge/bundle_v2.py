#!/usr/bin/env python3
"""Bundle H29 + V2 (colour-blind contour gate): fit, runner, verification and a DRAFT freeze manifest.
Nothing is written under frozen/ until the owner approves (`freeze` refuses without --approved).

    illumination_edge/run.sh bundle_v2.py fit                      # global (t, w) on the 25 development images
    illumination_edge/run.sh bundle_v2.py verify [--workers 6]     # runner vs Study-1d evaluation on the 25 images
    illumination_edge/run.sh bundle_v2.py draft                    # frozen_drafts/bundle_h29_v2/ (params, MANIFEST.draft)
    illumination_edge/run.sh bundle_v2.py run --stems ... --img-dir I --isd-dir D --raw-dir R [--geom-dir G] --out O
    illumination_edge/run.sh bundle_v2.py freeze --approved        # only after owner approval

Arms written per image (<out>/<arm>/<stem>.npz: illum, w_illum, w_union if --geom-dir):
  baseline   frozen step - material, soft map r0 2 / sigma 1
  h29        candidate 1's detections (frozen candidates_v2.material_h29), soft 2 / 1        (secondary 1: H29 alone)
  v2         step - material + the V2 gate, soft 2 / 1                                       (secondary 2: fix alone)
  bundle     H29 + the V2 gate, soft 2 / 1                                                   (primary)
V2 gate (Study 1d): per 8-connected contour of the arm's mask, m = 1 if it continues across a frozen material edge or a
strong raw step edge with a constant along-ISD step (study1c, type M or R); otherwise m = 1 / (1 + exp((z - t) / w)),
z = (p - 0.5) / (sqrt(sigma_th1^2 + sigma_ISD,img^2) / theta_un) from the contour's median step vector and ISD
(study1d z_variant V2). sigma_ISD,img from the image's frozen step - material contours >= 16 px with extended
continuation (>= 3; else the pooled development value, a frozen constant). The soft map becomes soft x m(nearest
detection): w_illum = 1 - (1 - w_illum_2/1) m. (t, w) = one global pair fitted on the 25 development images (`fit`;
maximum pooled weight-form D(0.25) of H29 + V2 vs H29-only), used for both gated arms.
"""

import argparse
import datetime as dt
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import distance_transform_edt

import common as C

HERE = Path(__file__).resolve().parent
DRAFT = HERE / "frozen_drafts" / "bundle_h29_v2"
FROZEN = HERE / "frozen" / "bundle_h29_v2"
OUT = C.OUT / "bundle_v2"
CODE = ["illumination_edge/bundle_v2.py", "illumination_edge/candidates_v2.py", "illumination_edge/study1c.py",
        "illumination_edge/study1d.py", "illumination_edge/study1e.py", "illumination_edge/study1b_cues.py",
        "illumination_edge/walkthrough_h35.py", "illumination_edge/major_edges.py", "illumination_edge/make_benchmark.py",
        "illumination_edge/importance.py", "illumination_edge/common.py", "log_chromaticity/material_edges.py"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def params():
    p = DRAFT / "params.json"
    if FROZEN.joinpath("params.json").exists():
        p = FROZEN / "params.json"
    return json.loads(p.read_text())


def cmd_fit(a):
    import study1c as S1C
    import study1d as S1D
    Z, desc, keys, by_img = S1D.load()
    cal, pooled = S1D.calibrate(Z)
    zmap = {k: {cid: S1D.z_variant(f, cal[k], "V2") for cid, f in Z[k]["arms"]["H29"]["feats"].items()} for k in keys}
    base = {}
    for k in keys:
        base.update(S1D.cells_for(Z[k], "H29", {}, None))
    R = [r for k in keys for r in by_img[k]]
    best, bk, table = -1e9, None, []
    for t in S1D.T_GRID:
        for w in S1D.W_GRID:
            cl = {}
            for k in keys:
                cl.update(S1D.cells_for(Z[k], "H29", zmap[k], dict(t=t, w=w)))
            d = S1C.stats(R, cl, base, keys, reps=1)[0.25][0]
            table.append((t, w, d))
            if d > best:
                best, bk = d, (t, w)
    DRAFT.mkdir(parents=True, exist_ok=True)
    P = dict(t=bk[0], w=bk[1], fit_D025_vs_h29=best, grid=dict(t=S1D.T_GRID, w=S1D.W_GRID),
             pooled_sigma_isd_rad=pooled["sigma"], pooled_bias_rad=[pooled["b1"], pooled["b2"]], sigma_floor_rad=float(S1D.FLOOR),
             calibration=dict(min_contours=3, contour_min_px=16, spread="68th percentile of |theta1 - median theta1|",
                              noise="median own-direction variance removed"),
             veto="continuation type M or R (study1c)", soft=dict(r0=2.0, sigma=1.0, w_min=0.05), remove_px=2.0,
             fitted_on="dev v2 (10) + the 15 former held-out images (development data)", fitted_at=dt.datetime.now().isoformat(timespec="seconds"))
    (DRAFT / "params.json").write_text(json.dumps(P, indent=1))
    (DRAFT / "fit_grid.json").write_text(json.dumps(table))
    print("global (t, w) =", bk, f"pooled D(0.25) vs H29-only {best:+.4f}")


def gate_mask(mask, ctx, cal, P, feats_cache=None):
    """Per-contour m for every 8-connected component of mask; returns (lab, m_of)."""
    import study1c as S1C
    import study1d as S1D
    lab, n = ndi.label(mask, structure=np.ones((3, 3)))
    ctx["lab_cache"] = {id(mask): lab}
    feats, _ = S1C.contour_features(mask, list(range(1, n + 1)), ctx)
    m_of = np.ones(n + 1)
    for k, f in feats.items():
        if f is None or f["cM"] or f["cR"]:
            continue
        z = S1D.z_variant(f, cal, "V2")
        if z is not None:
            m_of[k] = 1.0 / (1.0 + np.exp((z - P["t"]) / P["w"]))
    return lab, m_of


def run_image(img, isd_raw, raw, gw=None, P=None):
    import candidates_v2 as CV
    import study1c as S1C
    import study1d as S1D
    import study1e as S1E
    P = P or params()
    mat2, mat0 = CV.material_h29(img, isd_raw)
    sm = raw & ~(C.dist_to(mat0) <= P["remove_px"])
    h29 = raw & ~(C.dist_to(mat2) <= P["remove_px"])
    ctx = S1E.build_ctx(img, isd_raw, raw, mat0)
    # calibration from step - material contours >= 16 px with extended continuation
    lab_sm, n_sm = ndi.label(sm, structure=np.ones((3, 3)))
    ctx["lab_cache"] = {id(sm): lab_sm}
    long_ids = [int(k) for k in np.flatnonzero(np.bincount(lab_sm.ravel()) >= 16) if k > 0]
    fs, _ = S1C.contour_features(sm, long_ids, ctx)
    A = [S1D.angles(f) for f in fs.values() if f and f["n"] >= 16 and (f["cM"] or f["cR"])]
    A = [x for x in A if x]
    if len(A) >= 3:
        b1 = float(np.median([x["t1"] for x in A]))
        q = float(np.percentile([abs(x["t1"] - b1) for x in A], 68))
        sig = max(np.sqrt(max(q ** 2 - np.median([x["s1"] ** 2 for x in A]), 0)), P["sigma_floor_rad"])
        cal = dict(sigma=float(sig), b1=b1, b2=float(np.median([x["t2"] for x in A])), src="image", n=len(A))
    else:
        cal = dict(sigma=P["pooled_sigma_isd_rad"], b1=P["pooled_bias_rad"][0], b2=P["pooled_bias_rad"][1], src="pooled", n=len(A))
    out = {}
    for arm, mask, gated in (("baseline", sm, False), ("h29", h29, False), ("v2", sm, True), ("bundle", h29, True)):
        wi = CV.w_illum(mask, P["soft"]["r0"], P["soft"]["sigma"])
        if gated and mask.any():
            lab, m_of = gate_mask(mask, ctx, cal, P)
            _, (ir, ic) = distance_transform_edt(~mask, return_indices=True)
            mm = m_of[lab[ir, ic]]
            wi = np.where(mm >= 1.0, wi, 1.0 - (1.0 - wi.astype(np.float64)) * mm).astype(np.float32)
        r = dict(illum=mask, w_illum=wi.astype(np.float32))
        if gw is not None:
            r["w_union"] = np.clip(np.minimum(gw, wi), P["soft"]["w_min"], 1).astype(np.float32)
        out[arm] = r
    return out, cal


def _run_one(job):
    cv2.setNumThreads(1)
    stem, img_p, isd_p, raw_p, geom_p, out = job
    img = C.load_rgb(img_p)
    isd = cv2.imread(str(isd_p), cv2.IMREAD_UNCHANGED)
    raw = np.load(raw_p)["illum"].astype(bool)
    gw = np.load(geom_p)["w"].astype(np.float32) if geom_p else None
    res, cal = run_image(img, isd, raw, gw)
    for arm, r in res.items():
        (Path(out) / arm).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(Path(out) / arm / f"{stem}.npz", **r)
    return stem, cal


def cmd_run(a):
    jobs = [(s, Path(a.img_dir) / f"{s}.tif", Path(a.isd_dir) / f"{s}_isd.tiff", Path(a.raw_dir) / f"{s}.npz",
             (Path(a.geom_dir) / f"{s}.npz") if a.geom_dir else None, a.out) for s in a.stems]
    with ProcessPoolExecutor(a.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        cals = dict(ex.map(_run_one, jobs))
    (Path(a.out) / "run_log.json").write_text(json.dumps(dict(at=dt.datetime.now().isoformat(timespec="seconds"), stems=a.stems,
                                                              params_sha256=sha(DRAFT / "params.json"), calibration=cals), indent=1, default=float))


def _verify_one(job):
    cv2.setNumThreads(1)
    import major_edges as MJ
    import pairs_score as PS
    import validation as V
    setname, stem, cfg, recs = job
    img = C.load_rgb(cfg["img"][stem])
    isd = cv2.imread(str(cfg["isd"][stem]), cv2.IMREAD_UNCHANGED)
    raw = np.load(cfg["raw"] / f"{stem}.npz")["illum"].astype(bool)
    res, cal = run_image(img, isd, raw)
    pairs = {q["t"]: q for q in cfg["pairs"] if q["image"] == stem}
    cells = {}
    for arm, r in res.items():
        il, wi = r["illum"], r["w_illum"]
        lg = MJ.long_only(il, 16)
        _, (ir, ic) = distance_transform_edt(~il, return_indices=True)
        nl = lg[ir, ic]
        c = {}
        for rr in recs:
            zr, zc, _, _ = V.band(pairs[rr["t"]], il.shape, rr["edge_pos"])
            rel = wi[zr, zc] < 0.5
            c[rr["t"]] = dict(wrel=bool(rel.any()), wrel_long=bool((rel & nl[zr, zc]).any()))
        cells[arm] = c
    return f"{setname}|{stem}", cells, cal


def cmd_verify(a):
    import study1b_cues as S1
    import study1d as S1D
    import walkthrough as W
    P = params()
    Z, desc, keys, by_img = S1D.load()
    cal, _ = S1D.calibrate(Z)
    jobs = []
    for setname in ("dev", "heldout"):
        cfg = W.set_config(setname)
        D = json.loads(S1.DESC[setname].read_text())["recs"]
        jobs += [(setname, s, cfg, [r for r in D if r["image"] == s]) for s in cfg["stems"]]
    with ProcessPoolExecutor(a.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        res = list(ex.map(_verify_one, jobs))
    mism = {"bundle": 0, "h29": 0, "baseline": 0}
    cal_diff = 0
    for key, cells, c_run in res:
        ref = {"bundle": S1D.cells_for(Z[key], "H29", {cid: S1D.z_variant(f, cal[key], "V2") for cid, f in Z[key]["arms"]["H29"]["feats"].items()}, dict(t=P["t"], w=P["w"])),
               "h29": S1D.cells_for(Z[key], "H29", {}, None), "baseline": S1D.cells_for(Z[key], "SM", {}, None)}
        for arm in mism:
            mism[arm] += sum(cells[arm][t]["wrel"] != ref[arm][t]["wrel"] or cells[arm][t]["wrel_long"] != ref[arm][t]["wrel_long"] for t in ref[arm])
        cal_diff += abs(c_run["sigma"] - cal[key]["sigma"]) > 1e-9
    ok = all(v == 0 for v in mism.values()) and cal_diff == 0
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "verify.json").write_text(json.dumps(dict(ok=ok, mismatched_pairs=mism, calibration_mismatches=cal_diff, images=len(res)), indent=1))
    print("pair mismatches (runner vs Study-1d evaluation):", mism, "| calibration mismatches:", cal_diff, "| VERIFY", "OK" if ok else "FAILED")


def cmd_draft(a):
    vf = OUT / "verify.json"
    v = json.loads(vf.read_text()) if vf.exists() else dict(ok=False)
    M = dict(status="DRAFT (not frozen; owner approval required)", drafted_at=dt.datetime.now().isoformat(timespec="seconds"),
             name="bundle_h29_v2", description="H29 + V2 colour-blind contour gate (primary); H29 alone and V2 alone (secondaries); baseline",
             params="params.json", params_sha256=sha(DRAFT / "params.json"), code={c: sha(C.CODEBASE / c) for c in CODE},
             depends_on={"frozen/candidate1/MANIFEST.json": sha(HERE / "frozen" / "candidate1" / "MANIFEST.json"),
                         "frozen/MANIFEST.json": sha(HERE / "frozen" / "MANIFEST.json")},
             verify=dict(file=str(vf), ok=v.get("ok"), sha256=sha(vf) if vf.exists() else None))
    (DRAFT / "MANIFEST.draft.json").write_text(json.dumps(M, indent=1))
    (DRAFT / "README.md").write_text("# bundle_h29_v2 (DRAFT)\n\nH29 + V2 colour-blind contour gate. Runner: `bundle_v2.py` (docstring). "
                                     "Parameters: `params.json` (global (t, w) fitted on the 25 development images). This folder is a draft; "
                                     "`bundle_v2.py freeze --approved` copies it to `frozen/bundle_h29_v2/` read-only after owner approval.\n")
    print("draft written:", DRAFT)


def cmd_freeze(a):
    if not a.approved:
        raise SystemExit("refusing: the freeze needs the owner's approval (--approved)")
    if FROZEN.exists():
        raise SystemExit(f"{FROZEN} exists")
    raise SystemExit("not implemented until approval: copy the draft, re-hash, chmod 444 (to be added when approved)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fit")
    sub.add_parser("draft")
    v = sub.add_parser("verify")
    v.add_argument("--workers", type=int, default=6)
    r = sub.add_parser("run")
    r.add_argument("--stems", nargs="+", required=True)
    for k in ("img-dir", "isd-dir", "raw-dir", "out"):
        r.add_argument(f"--{k}", required=True)
    r.add_argument("--geom-dir")
    r.add_argument("--workers", type=int, default=6)
    f = sub.add_parser("freeze")
    f.add_argument("--approved", action="store_true")
    a = ap.parse_args()
    cv2.setNumThreads(1)
    {"fit": cmd_fit, "verify": cmd_verify, "draft": cmd_draft, "run": cmd_run, "freeze": cmd_freeze}[a.cmd](a)


if __name__ == "__main__":
    main()
