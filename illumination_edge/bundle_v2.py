#!/usr/bin/env python3
"""Bundle H29 + V2 (colour-blind contour gate): fit, runner, verification and a DRAFT freeze manifest.
Nothing is written under frozen/ until the owner approves (`freeze` refuses without --approved).

    illumination_edge/run.sh bundle_v2.py fit                      # gate form and (t, w) by leave-one-image-out
    illumination_edge/run.sh bundle_v2.py verify [--workers 6]     # runner (code copies) vs Study-1d evaluation; copies vs originals
    illumination_edge/run.sh bundle_v2.py power                    # fresh-set power for the chosen gate (20 i + 20 m, N = 80)
    illumination_edge/run.sh bundle_v2.py draft                    # frozen_drafts/bundle_h29_v2/ (params, MANIFEST.draft)
    illumination_edge/run.sh bundle_v2.py run --stems ... --img-dir I --isd-dir D --raw-dir R [--geom-dir G] --out O
    illumination_edge/run.sh bundle_v2.py freeze --approved        # only after owner approval

Code: the Study 1b-1e scripts the runner needs are unchanged copies in frozen_drafts/bundle_h29_v2/code/ (hashed in the
manifest); this file puts that folder first on sys.path (`--use-originals`, for verification only, does not).
Arms written per image (<out>/<arm>/<stem>.npz: illum, w_illum, w_union if --geom-dir):
  baseline   frozen step - material, soft map r0 2 / sigma 1
  h29        candidate 1's detections (frozen candidates_v2.material_h29), soft 2 / 1        (secondary 1: H29 alone)
  v2         step - material + the V2 gate, soft 2 / 1                                       (secondary 2: fix alone)
  bundle     H29 + the V2 gate, soft 2 / 1                                                   (primary)
V2 gate (Study 1d): per 8-connected contour of the arm's mask, m = 1 if it continues across a frozen material edge or a
strong raw step edge with a constant along-ISD step (study1c, type M or R); otherwise m = f(z), with
z = (p - 0.5) / (sqrt(sigma_th1^2 + sigma_ISD,img^2) / theta_un) (study1d z_variant V2) and
  sigmoid  f(z) = 1 / (1 + exp((z - t) / w))            linear  f(z) = clip(1 - (z - t) / w, 0, 1)
sigma_ISD,img from the image's frozen step - material contours >= 16 px with extended continuation (>= 3; else the
pooled development value, a frozen constant). w_illum = 1 - (1 - w_illum_2/1) m(nearest detection).
Fit (owner 2026-11-12): sigmoid w in {1, 2, 3, 4, 6, 8, 12} and linear w in {2, 4, 6, 8, 12, 16}, t in {-1 .. 4};
leave-one-image-out over the 25 development images, each fold maximising pooled weight-form D(0.25) of H29 + gate vs
H29-only on the other 24. Chosen = the most frequent fold choice (ties: the better in-sample D). If it is a sigmoid at
w = 12 (grid edge), the linear form is frozen instead (its most frequent fold choice among linear settings).
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DRAFT = HERE / "frozen_drafts" / "bundle_h29_v2"
FROZEN = HERE / "frozen" / "bundle_h29_v2"
CODE_DIR = (FROZEN if (FROZEN / "code").exists() else DRAFT) / "code"
if "--use-originals" not in sys.argv:
    sys.path.insert(0, str(CODE_DIR))

import argparse
import datetime as dt
import hashlib
import json
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import distance_transform_edt

import common as C

OUT = C.OUT / "bundle_v2"
T_GRID = [-1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4]
SIG_W = [1, 2, 3, 4, 6, 8, 12]
LIN_W = [2, 4, 6, 8, 12, 16]
COPIES = ["study1b_cues.py", "study1c.py", "study1d.py", "study1e.py", "walkthrough.py"]
CODE = ["illumination_edge/bundle_v2.py", "illumination_edge/candidates_v2.py", "illumination_edge/walkthrough_h35.py",
        "illumination_edge/major_edges.py", "illumination_edge/make_benchmark.py", "illumination_edge/importance.py",
        "illumination_edge/common.py", "log_chromaticity/material_edges.py"]
IMPORT_ONLY = []                                          # walkthrough.py is a hashed copy since 2026-11-12 (owner)
DESC = {"dev": HERE / "walkthrough" / "desc_dev_frozen.json", "heldout": HERE / "heldout_frozen" / "desc_heldout.json"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def params():
    p = FROZEN / "params.json" if (FROZEN / "params.json").exists() else DRAFT / "params.json"
    return json.loads(p.read_text())


def m_of_z(z, P):
    if P.get("form", "sigmoid") == "linear":
        return float(np.clip(1.0 - (z - P["t"]) / P["w"], 0.0, 1.0))
    return 1.0 / (1.0 + np.exp((z - P["t"]) / P["w"]))


def cells_form(d, base, zmap, P):
    """Study-1d zone evaluation (study1d.cells_for) with the gate form of P (None = no gate)."""
    A = d["arms"][base]
    m_of = {}
    for k, f in A["feats"].items():
        if P is None or f is None or f["cM"] or f["cR"]:
            m_of[int(k)] = 1.0
            continue
        z = zmap.get(k)
        m_of[int(k)] = m_of_z(z, P) if z is not None else 1.0
    out = {}
    for t, z in A["zones"].items():
        s_ = np.array(z["wi"], dtype=np.float32)
        mm = np.array([m_of.get(int(c), 1.0) for c in z["cid"]]) if len(s_) else np.zeros(0)
        rel = np.where(mm >= 1.0, s_, 1.0 - (1.0 - s_.astype(np.float64)) * mm) < 0.5 if len(s_) else np.zeros(0, bool)
        out[t] = dict(wrel=bool(rel.any()), wrel_long=bool((rel & np.array(z["nl"], bool)).any()) if len(s_) else False,
                      harm=bool((rel & np.array(z["gh"], bool)).any()) if len(s_) else False)
    return out


def dev_load():
    """Development-data loader for fit / verify / power: the copies resolve data paths relative to their own folder, so
    the descriptor paths are pointed at the real files (the copies' code is not changed)."""
    import study1b_cues as S1
    import study1d as S1D
    S1.DESC = dict(DESC)
    return S1D.load()


def settings():
    return [dict(form="sigmoid", t=t, w=w) for t in T_GRID for w in SIG_W] + [dict(form="linear", t=t, w=w) for t in T_GRID for w in LIN_W]


def key_of(P):
    return (P["form"], P["t"], P["w"])


def cmd_fit(a):
    import study1c as S1C
    import study1d as S1D
    Z, desc, keys, by_img = dev_load()
    cal, pooled = S1D.calibrate(Z)
    zmap = {k: {cid: S1D.z_variant(f, cal[k], "V2") for cid, f in Z[k]["arms"]["H29"]["feats"].items()} for k in keys}
    base = {b: {} for b in ("SM", "H29")}
    for k in keys:
        for b in ("SM", "H29"):
            base[b].update(cells_form(Z[k], b, {}, None))
    # sanity: the sigmoid path equals study1d.cells_for
    chk = sum(cells_form(Z[k], "H29", zmap[k], dict(form="sigmoid", t=1, w=6))[t] != v
              for k in keys for t, v in S1D.cells_for(Z[k], "H29", zmap[k], dict(t=1, w=6)).items())
    S = settings()
    grid = {key_of(P): {k: cells_form(Z[k], "H29", zmap[k], P) for k in keys} for P in S}
    R_all = [r for k in keys for r in by_img[k]]

    def pooled_D(ks, P):
        R = [r for k in ks for r in by_img[k]]
        merged = {}
        for k in ks:
            merged.update(grid[key_of(P)][k])
        return S1C.stats(R, merged, base["H29"], ks, reps=1)[0.25][0]

    insample = {key_of(P): pooled_D(keys, P) for P in S}
    folds, oof = {}, {}
    for k_out in keys:
        tr = [k for k in keys if k != k_out]
        bestP = max(S, key=lambda P: pooled_D(tr, P))
        folds[k_out] = key_of(bestP)
        oof.update(grid[key_of(bestP)][k_out])
    cnt = Counter(folds.values())
    top = max(cnt.values())
    chosen = max([k for k, v in cnt.items() if v == top], key=lambda k: insample[k])
    edge = chosen[0] == "sigmoid" and chosen[2] == max(SIG_W)
    final = chosen
    if edge:
        lin = Counter(v for v in folds.values() if v[0] == "linear")
        if lin:
            topl = max(lin.values())
            final = max([k for k, v in lin.items() if v == topl], key=lambda k: insample[k])
        else:
            final = max([k for k in insample if k[0] == "linear"], key=lambda k: insample[k])
    Pf = dict(form=final[0], t=final[1], w=final[2])
    fixed = {}
    for k in keys:
        fixed.update(grid[final][k])
    scopes = (("dev", [k for k in keys if k.startswith("dev|")]), ("the 15", [k for k in keys if k.startswith("heldout|")]), ("pooled", keys))
    fm = lambda t: f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]{' ✓' if t[1] > 0 else ''}"
    L = ["# Bundle gate fit: sigmoid vs linear, leave-one-image-out (25 development images)", "",
         f"Grid: sigmoid w {SIG_W}, linear w {LIN_W}, t {T_GRID}. Sigmoid path check vs study1d.cells_for: {chk} mismatches.", "",
         "Fold choices (form, t, w) × folds: " + ", ".join(f"{k} × {v}" for k, v in cnt.most_common()), "",
         f"Most frequent: {chosen} (in-sample D(0.25) vs H29-only {insample[chosen]:+.4f}). Grid edge (sigmoid w = {max(SIG_W)}): {'yes' if edge else 'no'}."
         + (f" → linear form frozen: {final} (in-sample {insample[final]:+.4f})." if edge else ""), "",
         f"**Chosen for the freeze: form {Pf['form']}, t = {Pf['t']}, w = {Pf['w']}.**"
         + (" [flag] w is the edge of the linear grid." if Pf["form"] == "linear" and Pf["w"] == max(LIN_W) else ""), "",
         "## D(λ), weight form, image bootstrap (2000, seed 0); LOO ranges", "",
         "| setting | comparison | scope | Δrecall | Δconf_long | D(0.25) [CI]; LOO | D(0.5) [CI]; LOO |", "|---|---|---|---|---|---|---|"]
    for nm, ca in (("chosen setting, fixed (in sample)", fixed), ("leave-one-image-out (out of fold)", oof)):
        for refn, cr in (("vs step − material", base["SM"]), ("vs H29-only", base["H29"])):
            for sc, ks in scopes:
                R = [r for k in ks for r in by_img[k]]
                o = S1C.stats(R, ca, cr, ks)
                l25, l5 = S1D.loo(by_img, ks, ca, cr, 0.25), S1D.loo(by_img, ks, ca, cr, 0.5)
                L.append(f"| {nm} | {refn} | {sc} | {o['dr']:+.4f} | {o['dc']:+.4f} | {fm(o[0.25])}; {l25[0]:+.4f} to {l25[1]:+.4f} | {fm(o[0.5])}; {l5[0]:+.4f} to {l5[1]:+.4f} |")
    L += ["", "In-sample D(0.25) vs H29-only, best per form: " +
          "; ".join(f"{fmn}: {max((k for k in insample if k[0] == fmn), key=lambda k: insample[k])} {max(v for k, v in insample.items() if k[0] == fmn):+.4f}" for fmn in ("sigmoid", "linear"))]
    DRAFT.mkdir(parents=True, exist_ok=True)
    (DRAFT / "MANIFEST.draft.json").unlink(missing_ok=True)          # stale after a refit; `draft` rewrites it
    P = dict(form=Pf["form"], t=Pf["t"], w=Pf["w"], fold_choices={k: list(v) for k, v in folds.items()}, insample_D025_vs_h29=insample[final],
             grid=dict(t=T_GRID, sigmoid_w=SIG_W, linear_w=LIN_W), pooled_sigma_isd_rad=pooled["sigma"], pooled_bias_rad=[pooled["b1"], pooled["b2"]],
             sigma_floor_rad=float(S1D.FLOOR), calibration=dict(min_contours=3, contour_min_px=16, spread="68th percentile of |theta1 - median theta1|",
                                                                noise="median own-direction variance removed"),
             veto="continuation type M or R (study1c)", soft=dict(r0=2.0, sigma=1.0, w_min=0.05), remove_px=2.0,
             fitted_on="dev v2 (10) + the 15 former held-out images (development data)", fitted_at=dt.datetime.now().isoformat(timespec="seconds"))
    (DRAFT / "params.json").write_text(json.dumps(P, indent=1))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "oof_cells.json").write_text(json.dumps(oof))
    (HERE / "walkthrough" / "study1e" / "bundle_fit.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def gate_mask(mask, ctx, cal, P):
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
            m_of[k] = m_of_z(z, P)
    return lab, m_of


def arm_gates(img, isd_raw, raw, P):
    """Masks of the four arms and, for the gated arms, the per-pixel gate m (None = ungated)."""
    import candidates_v2 as CV
    import study1c as S1C
    import study1d as S1D
    import study1e as S1E
    mat2, mat0 = CV.material_h29(img, isd_raw)
    sm = raw & ~(C.dist_to(mat0) <= P["remove_px"])
    h29 = raw & ~(C.dist_to(mat2) <= P["remove_px"])
    ctx = S1E.build_ctx(img, isd_raw, raw, mat0)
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
    arms = {}
    for arm, mask, gated in (("baseline", sm, False), ("h29", h29, False), ("v2", sm, True), ("bundle", h29, True)):
        mm = None
        if gated and mask.any():
            lab, m_of = gate_mask(mask, ctx, cal, P)
            _, (ir, ic) = distance_transform_edt(~mask, return_indices=True)
            mm = m_of[lab[ir, ic]]
        arms[arm] = (mask, mm)
    return arms, cal


def apply_width(mask, mm, r0, sigma, w_min, gw=None):
    """w_illum (and w_union) of one arm at soft width (r0, sigma): the gate m (per pixel, from the nearest detection)
    scales the soft map: w_illum = 1 - (1 - w_illum_width) m."""
    import candidates_v2 as CV
    wi = CV.w_illum(mask, r0, sigma)
    if mm is not None:
        wi = np.where(mm >= 1.0, wi, 1.0 - (1.0 - wi.astype(np.float64)) * mm).astype(np.float32)
    r = dict(illum=mask, w_illum=wi.astype(np.float32))
    if gw is not None:
        r["w_union"] = np.clip(np.minimum(gw, wi), w_min, 1).astype(np.float32)
    return r


def run_image(img, isd_raw, raw, gw=None, P=None):
    P = P or params()
    arms, cal = arm_gates(img, isd_raw, raw, P)
    return {arm: apply_width(mask, mm, P["soft"]["r0"], P["soft"]["sigma"], P["soft"]["w_min"], gw) for arm, (mask, mm) in arms.items()}, cal


def check_manifest():
    m = (FROZEN if (FROZEN / "MANIFEST.json").exists() else DRAFT)
    mf = m / ("MANIFEST.json" if (m / "MANIFEST.json").exists() else "MANIFEST.draft.json")
    if not mf.exists():
        return "no manifest"
    M = json.loads(mf.read_text())
    bad = [p for p, h in M["code"].items() if sha(C.CODEBASE / p) != h]
    bad += [f"code/{p}" for p, h in M.get("code_copies", {}).items() if sha(CODE_DIR / p) != h]
    if sha(m / "params.json") != M["params_sha256"]:
        bad.append("params.json")
    if bad:
        raise SystemExit(f"bundle files changed since the manifest: {bad}")
    return mf.name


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
    chk = check_manifest() if not a.use_originals else "originals (verification only)"
    jobs = [(s, Path(a.img_dir) / f"{s}.tif", Path(a.isd_dir) / f"{s}_isd.tiff", Path(a.raw_dir) / f"{s}.npz",
             (Path(a.geom_dir) / f"{s}.npz") if a.geom_dir else None, a.out) for s in a.stems]
    with ProcessPoolExecutor(a.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        cals = dict(ex.map(_run_one, jobs))
    (Path(a.out) / "run_log.json").write_text(json.dumps(dict(at=dt.datetime.now().isoformat(timespec="seconds"), stems=a.stems, manifest=chk,
                                                              code_dir=str(CODE_DIR) if not a.use_originals else "originals",
                                                              params_sha256=sha(DRAFT / "params.json"), calibration=cals), indent=1, default=float))


def _verify_one(job):
    cv2.setNumThreads(1)
    import major_edges as MJ
    import validation as V
    setname, stem, det, cfg, recs = job
    pairs = {q["t"]: q for q in cfg["pairs"] if q["image"] == stem}
    cells = {}
    for arm in ("baseline", "h29", "v2", "bundle"):
        z = np.load(Path(det) / arm / f"{stem}.npz")
        il, wi = z["illum"].astype(bool), z["w_illum"]
        lg = MJ.long_only(il, 16)
        _, (ir, ic) = distance_transform_edt(~il, return_indices=True)
        nl = lg[ir, ic]
        c = {}
        for rr in recs:
            zr, zc, _, _ = V.band(pairs[rr["t"]], il.shape, rr["edge_pos"])
            rel = wi[zr, zc] < 0.5
            c[rr["t"]] = dict(wrel=bool(rel.any()), wrel_long=bool((rel & nl[zr, zc]).any()))
        cells[arm] = c
    return f"{setname}|{stem}", cells


def cmd_verify(a):
    import study1d as S1D
    import walkthrough as W
    P = params()
    Z, desc, keys, by_img = dev_load()
    cal, _ = S1D.calibrate(Z)
    groups = {}
    cfgs = {s: W.set_config(s) for s in ("dev", "heldout")}
    for setname, cfg in cfgs.items():
        for s in cfg["stems"]:
            groups.setdefault((setname, str(Path(cfg["img"][s]).parent), str(Path(cfg["isd"][s]).parent)), []).append(s)
    runs = {"copies": OUT / "verify_copies", "originals": OUT / "verify_originals"}
    for tag, out in runs.items():
        for (setname, idir, sdir), ss in groups.items():
            cmd = [sys.executable, str(Path(__file__)), "run", "--stems", *ss, "--img-dir", idir, "--isd-dir", sdir,
                   "--raw-dir", str(cfgs[setname]["raw"]), "--out", str(out / setname), "--workers", str(a.workers)]
            if tag == "originals":
                cmd.append("--use-originals")
            subprocess.run(cmd, check=True)
    # (1) copies vs originals: every array bit-identical
    diff = 0
    for setname, cfg in cfgs.items():
        for s in cfg["stems"]:
            for arm in ("baseline", "h29", "v2", "bundle"):
                x = np.load(runs["copies"] / setname / arm / f"{s}.npz")
                y = np.load(runs["originals"] / setname / arm / f"{s}.npz")
                diff += sum(not np.array_equal(x[k], y[k]) for k in x.files)
    # (2) runner (copies) vs the Study-1d evaluation with the chosen gate
    jobs = []
    for setname, cfg in cfgs.items():
        D = json.loads(DESC[setname].read_text())["recs"]
        jobs += [(setname, s, runs["copies"] / setname, cfg, [r for r in D if r["image"] == s]) for s in cfg["stems"]]
    with ProcessPoolExecutor(a.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        res = list(ex.map(_verify_one, jobs))
    mism = {"bundle": 0, "h29": 0, "baseline": 0}
    for key, cells in res:
        zmap = {cid: S1D.z_variant(f, cal[key], "V2") for cid, f in Z[key]["arms"]["H29"]["feats"].items()}
        ref = {"bundle": cells_form(Z[key], "H29", zmap, P), "h29": cells_form(Z[key], "H29", {}, None), "baseline": cells_form(Z[key], "SM", {}, None)}
        for arm in mism:
            mism[arm] += sum(cells[arm][t]["wrel"] != ref[arm][t]["wrel"] or cells[arm][t]["wrel_long"] != ref[arm][t]["wrel_long"] for t in ref[arm])
    ok = diff == 0 and all(v == 0 for v in mism.values())
    (OUT / "verify.json").write_text(json.dumps(dict(ok=ok, gate=dict(form=P["form"], t=P["t"], w=P["w"]), copies_vs_originals_array_diffs=diff,
                                                     pair_mismatches_vs_study1d=mism, images=len(res), code_dir=str(CODE_DIR)), indent=1))
    print("copies vs originals: arrays differing", diff, "| pair mismatches vs Study 1d:", mism, "| VERIFY", "OK" if ok else "FAILED")


def cmd_power(a):
    """Fresh-set power for the chosen gate at 20 i + 20 m per image. Effect: the out-of-fold cells from `fit` (--effect
    oof) or the fixed chosen setting in sample (--effect insample), kept at --shrink of its size by SHIFTING the
    bootstrap distribution of D (variability unchanged). Simulation otherwise as study1e power-designs."""
    import study1d as S1D
    Z, desc, keys, by_img = dev_load()
    P0 = params()
    if a.effect == "oof":
        ca = json.loads((OUT / "oof_cells.json").read_text())
    else:
        cal, _ = S1D.calibrate(Z)
        ca = {}
        for k in keys:
            zmap = {cid: S1D.z_variant(f, cal[k], "V2") for cid, f in Z[k]["arms"]["H29"]["feats"].items()}
            ca.update(cells_form(Z[k], "H29", zmap, P0))
    sh = a.shrink
    cr = {}
    for k in keys:
        cr.update(cells_form(Z[k], "SM", {}, None))
    per = []
    for k in keys:
        rows = {"i": [], "b": [], "m": []}
        for r in by_img[k]:
            t, w = r["t"], r["w4"]
            if r["type"] == "m":
                a_, r_ = ca[t]["wrel_long"], cr[t]["wrel_long"]
                rows["m"].append([0, 0, 0, w * a_, w, w * r_])
            else:
                a_, r_ = ca[t]["wrel"], cr[t]["wrel"]
                rows[r["type"]].append([w * a_, w, w * r_, 0, 0, 0])
        per.append({g: np.array(v).reshape(-1, 6) for g, v in rows.items()})
    # Shrinking the effect = shifting it (variability kept): scaling the per-pair differences would scale every
    # bootstrap D by the same factor and leave the sign of the lower bound, hence the power, unchanged.
    X = np.concatenate([np.concatenate([p_["i"], p_["b"], p_["m"]]) for p_ in per]).sum(0)
    d_dev = {lam: (X[0] - X[2]) / X[1] - lam * (X[3] - X[5]) / X[4] for lam in (0.25, 0.5)}
    shift = {lam: (1 - sh) * d_dev[lam] for lam in d_dev}
    d_eff = sh * d_dev[0.25]
    di, dm = 20, 20
    lines = []
    for n in a.ns:
      idx = np.random.default_rng(0).integers(0, n, (2000, n))
      rng = np.random.default_rng(1)
      h25 = h5 = 0
      cnt = []
      for _ in range(2000):
        rows_ = []
        for j in rng.integers(0, len(per), n):
            img = per[j]
            ni, nm, nb = len(img["i"]), len(img["m"]), len(img["b"])
            kb = int(round(di * nb / max(ni, 1)))
            parts = [img[g][rng.choice(nn, min(kk, nn), replace=False)] for g, kk, nn in (("i", di, ni), ("m", dm, nm), ("b", kb, nb)) if nn]
            X = np.concatenate(parts)
            rows_.append(X.sum(0))
            cnt.append(len(X))
        rows_ = np.array(rows_)
        S_ = rows_[idx].sum(1)
        dr = (S_[:, 0] - S_[:, 2]) / np.maximum(S_[:, 1], 1e-12)
        dc = (S_[:, 3] - S_[:, 5]) / np.maximum(S_[:, 4], 1e-12)
        h25 += np.percentile(dr - 0.25 * dc, 2.5) - shift[0.25] > 0
        h5 += np.percentile(dr - 0.5 * dc, 2.5) - shift[0.5] > 0
      P = params()
      lines.append(f"| {n} | {np.mean(cnt) * n:.0f} | {h25 / 2000:.3f} | {h5 / 2000:.3f} |")
      print(lines[-1], flush=True)
    with open(HERE / "walkthrough" / "study1e" / "bundle_fit.md", "a") as f:
        f.write(f"\n## Fresh-set power for the chosen gate ({P['form']}, t {P['t']}, w {P['w']}; 20 i + 20 m; effect: {a.effect} x {sh} by shift, target pooled D(0.25) {d_eff:+.4f}, D(0.5) {sh * d_dev[0.5]:+.4f})\n\n"
                "| N | pairs | P(D(0.25) lower > 0) | P(D(0.5) lower > 0) |\n|---|---|---|---|\n" + "\n".join(lines) + "\n")


def cmd_draft(a):
    vf = OUT / "verify.json"
    v = json.loads(vf.read_text()) if vf.exists() else dict(ok=False)
    M = dict(status="DRAFT (not frozen; owner approval required)", drafted_at=dt.datetime.now().isoformat(timespec="seconds"),
             name="bundle_h29_v2", description="H29 + V2 colour-blind contour gate (primary); H29 alone and V2 alone (secondaries); baseline",
             params="params.json", params_sha256=sha(DRAFT / "params.json"),
             code={c: sha(C.CODEBASE / c) for c in CODE},
             code_copies={p: sha(DRAFT / "code" / p) for p in COPIES},
             code_copies_note="unchanged copies of illumination_edge/<name> taken 2026-11-12; the runner imports these",
             import_only={c: sha(C.CODEBASE / c) for c in IMPORT_ONLY},
             import_only_note="imported at module load by the copies; recorded, not enforced (no function of it runs in the runner)",
             depends_on={"frozen/candidate1/MANIFEST.json": sha(HERE / "frozen" / "candidate1" / "MANIFEST.json"),
                         "frozen/MANIFEST.json": sha(HERE / "frozen" / "MANIFEST.json")},
             verify=dict(file=str(vf), ok=v.get("ok"), sha256=sha(vf) if vf.exists() else None))
    (DRAFT / "MANIFEST.draft.json").write_text(json.dumps(M, indent=1))
    P = params()
    (DRAFT / "README.md").write_text(f"# bundle_h29_v2 (DRAFT)\n\nH29 + V2 colour-blind contour gate ({P['form']}, t = {P['t']}, w = {P['w']}). "
                                     "Runner: `bundle_v2.py` (docstring); code copies in `code/`. Parameters: `params.json` (fitted on the 25 "
                                     "development images). This folder is a draft; `bundle_v2.py freeze --approved` makes `frozen/bundle_h29_v2/` "
                                     "read-only after owner approval.\n")
    print("draft written:", DRAFT)


def cmd_freeze(a):
    """Owner-approved freeze: the draft (params, code copies) is copied to frozen/bundle_h29_v2/, re-hashed there, the
    MANIFEST.json written, and every file made read-only. Refuses if the draft manifest no longer matches its files."""
    import shutil
    if not a.approved:
        raise SystemExit("refusing: the freeze needs the owner's approval (--approved)")
    if (FROZEN / "MANIFEST.json").exists():
        raise SystemExit(f"{FROZEN} is already frozen")
    D = json.loads((DRAFT / "MANIFEST.draft.json").read_text())
    stale = [p for p, h in D["code"].items() if sha(C.CODEBASE / p) != h]
    stale += [f"code/{p}" for p, h in D["code_copies"].items() if sha(DRAFT / "code" / p) != h]
    if sha(DRAFT / "params.json") != D["params_sha256"] or not D["verify"]["ok"]:
        stale.append("params.json or verify")
    if stale:
        raise SystemExit(f"draft manifest stale: {stale}; re-run verify and draft first")
    (FROZEN / "code").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(DRAFT / "params.json", FROZEN / "params.json")
    for p in D["code_copies"]:
        shutil.copyfile(DRAFT / "code" / p, FROZEN / "code" / p)
    M = dict(D)
    M.update(status="FROZEN", frozen_at=dt.datetime.now().isoformat(timespec="seconds"), approved=a.note,
             params_sha256=sha(FROZEN / "params.json"), code_copies={p: sha(FROZEN / "code" / p) for p in D["code_copies"]},
             code_copies_note=D["code_copies_note"].replace("taken", "taken (draft)") + "; frozen copies in frozen/bundle_h29_v2/code/",
             draft_manifest_sha256=sha(DRAFT / "MANIFEST.draft.json"))
    (FROZEN / "MANIFEST.json").write_text(json.dumps(M, indent=1))
    P = params()
    (FROZEN / "README.md").write_text(f"# bundle_h29_v2 (FROZEN {M['frozen_at']})\n\nH29 + V2 colour-blind contour gate ({P['form']}, t = {P['t']}, "
                                      f"w = {P['w']}); arms baseline / h29 / v2 / bundle. Runner: `bundle_v2.py run` (refuses if any file in "
                                      "MANIFEST.json changed); code copies in `code/`. Approved: " + a.note + ". Read-only.\n")
    for f in [FROZEN / "params.json", FROZEN / "MANIFEST.json", FROZEN / "README.md"] + [FROZEN / "code" / p for p in D["code_copies"]]:
        f.chmod(0o444)
    print("frozen:", FROZEN, M["frozen_at"], "| MANIFEST.json", sha(FROZEN / "MANIFEST.json"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("fit", "draft"):
        sub.add_parser(n)
    pw = sub.add_parser("power")
    pw.add_argument("--ns", type=int, nargs="+", default=[80])
    pw.add_argument("--effect", choices=["oof", "insample"], default="oof", help="out-of-fold cells, or the fixed chosen setting in sample")
    pw.add_argument("--shrink", type=float, default=0.5, help="share of the development effect kept (1 = unshrunk)")
    v = sub.add_parser("verify")
    v.add_argument("--workers", type=int, default=6)
    r = sub.add_parser("run")
    r.add_argument("--stems", nargs="+", required=True)
    for k in ("img-dir", "isd-dir", "raw-dir", "out"):
        r.add_argument(f"--{k}", required=True)
    r.add_argument("--geom-dir")
    r.add_argument("--workers", type=int, default=6)
    r.add_argument("--use-originals", action="store_true", help="verification only: import the original Study scripts")
    f = sub.add_parser("freeze")
    f.add_argument("--approved", action="store_true")
    f.add_argument("--note", default="owner, 2026-11-12 (chat review)")
    a = ap.parse_args()
    cv2.setNumThreads(1)
    {"fit": cmd_fit, "verify": cmd_verify, "draft": cmd_draft, "run": cmd_run, "freeze": cmd_freeze, "power": cmd_power}[a.cmd](a)


if __name__ == "__main__":
    main()
