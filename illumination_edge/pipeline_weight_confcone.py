#!/usr/bin/env python3
"""Pipeline study: arm "d, no confidence suppression inside the cone" (DECISIONS e2c20ec: the check passed, narrowly;
rule and code only; nothing pinned, built or solved until the owner says so). log_chromaticity env, label-free export:

    illumination_edge/run.sh pipeline_weight_confcone.py export   [--stems S ...] [--out DIR] [--workers 4]
    illumination_edge/run.sh pipeline_weight_confcone.py register [--out DIR]      # writes the manifest; pin its SHA-256
    illumination_edge/run.sh pipeline_weight_confcone.py check    --out DIR        # train only (labels): pair-level targeting

Rule (R = the relaxation map before shaping; weight = configuration 3's shaping, as every arm):
  d_nocone   R' = s(x) where the colour change at x lies inside the cone, else R_d(x).
             s = d's soft step (s_w0.1, direct reading; the file d's export recorded); R_d = d's registered R = s (1 - c_spread).
             Inside the cone: theta(x) <= atan(0.06) (3.43 deg, the frozen material detector's cone), theta = angle between
             the k = 9 Sobel colour-change vector v(x) and the unit ISD n(x), arctan2(|v - (v.n) n|, |v.n|) (as arm e and
             the confidence term's continuous base). Pixels with |v| = 0 or a non-finite theta count as outside.
             So the confidence term (cap + veto) keeps suppressing edges whose colour change leaves the cone, and stops
             suppressing edges whose colour change stays inside it.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import argparse
import json
import math
import multiprocessing
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import common as C
import pipeline_weight_contour_d as PWC
import shadow_guards as SG
import sobel_base_run as SBR

PB, WE = PWC.PB, PWC.WE
SB = SG.SB
ARM = "d_nocone"
CONE = math.atan(0.06)


def cfg_path():
    return PB.CFG_DIR / "weights" / f"{ARM}.json"


def theta(stem, k):
    img = SB.load_rgb(SBR.img_path(stem))
    n = SB.load_isd(SBR.isd_path(stem), img.shape).astype(np.float64)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    ch = SB.read_cache(SBR.CACHE, stem, int(k))[0]
    v = ch["v"].astype(np.float64).reshape(n.shape)
    vn = (v * n).sum(-1)
    dp = np.linalg.norm(v - vn[..., None] * n, axis=-1)
    th = np.arctan2(dp, np.abs(vn))
    ok = np.isfinite(th) & (ch["vmag"].reshape(th.shape) > 0)
    return np.where(ok, th, np.inf)


def R_nocone(stem, p):
    Rd = PWC.arm_R_checked("d_soft_conf", stem)
    f = C.CODEBASE / p["soft_step"]["maps"] / f"{stem}.npz"
    rec = json.loads((PB.OUTW / "d_soft_conf" / f"{stem}.json").read_text())
    if rec["info"]["s_soft"] != WE.sha(f):
        raise SystemExit(f"{f}: not the soft-step file d's export recorded")
    s = np.load(f)[p["soft_step"]["key"]].astype(np.float32)
    inside = theta(stem, p["cone"]["k"]) <= p["cone"]["theta_max_rad"]
    out = np.where(inside, s, Rd).astype(Rd.dtype)
    return out, dict(inside_px=int(inside.sum()), changed_px=int((out != Rd).sum()))


def one(job):
    stem, out = job
    cv2.setNumThreads(1)
    cfg = WE.load_weight_config(cfg_path(), require_pinned=False)
    R, info = R_nocone(stem, cfg["params"])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{stem}.npz", R=R)
    (out / f"{stem}.json").write_text(json.dumps(dict(stem=stem, weight_config=WE.record(cfg), entry=WE.entry(R), info=info,
                                                      code=dict(pipeline_weight_confcone=WE.sha(Path(__file__)))), indent=1))
    return stem, info


def export(stems, out, workers):
    stems = stems or PB.all80()
    d = PWC.out_dir(ARM, out)
    with ProcessPoolExecutor(min(workers, 4), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(one, [(s, str(d)) for s in stems]))
    print(json.dumps(dict(arm=ARM, out=str(d), images=len(res)), indent=1))


def register(out):
    cfg = WE.load_weight_config(cfg_path(), require_pinned=False)
    d = PWC.out_dir(ARM, out)
    ent = {}
    for s in PB.all80():
        R = np.load(d / f"{s}.npz")["R"]
        rec = json.loads((d / f"{s}.json").read_text())
        if WE.entry(R) != rec["entry"] or rec["weight_config"]["param_hash"] != cfg["param_hash"]:
            raise SystemExit(f"{s}: file differs from its export record")
        ent[s] = dict(WE.entry(R), file_sha256=WE.sha(d / f"{s}.npz"))
    print(ARM, "manifest SHA-256 to pin:", WE.write_manifest(cfg, ent, d / "manifest.json"))


def check(out):
    """Train only (reads annotations): R' >= R_d everywhere; pair readouts of R' against d's export values, for the
    registered category (strength checks item 2, 'confidence suppression (inside the cone)') and for every other pair."""
    import m_confusion as MC
    import material_trace as MT
    d = Path(out)
    st = PB.split_table()
    train = sorted(s for s, r in st.items() if r["split"] == "train")
    exp = json.loads((PB.OUTW / "export_pairs.json").read_text())
    strength = json.loads((PP.root("pipeline_study") / "eval" / "strength" / "results.json").read_text())
    cat = {(q["image"], q["id"]) for q in strength["item2"]["pairs"] if q["source"] == "confidence suppression (inside the cone)"}
    rows, never_lower = [], True
    for s in train:
        R = np.load(d / f"{s}.npz")["R"]
        Rd = np.load(PB.OUTW / "d_soft_conf" / f"{s}.npz")["R"]
        never_lower &= bool((R >= Rd).all())
        x = 1.0 - WE.shape(R)[0].astype(np.float64)
        dv = {r["id"]: r["value"] for r in exp[s]["d_soft_conf"]}
        txt = subprocess.run(["git", "show", f"{SBR.TAG}:metrics/annotations/{s}.json"], cwd=SBR.ROOT, check=True,
                             capture_output=True, text=True).stdout
        ones = np.ones(x.shape, bool)
        for p in json.loads(txt)["pairs"]:
            if p["type"] not in ("i", "m"):
                continue
            b = MC.seg_hits(MT.qd(p), ones)
            rows.append(dict(image=s, id=p["id"], type=p["type"], d=dv[p["id"]], new=float(x[b[:, 0], b[:, 1]].max()),
                             category=(s, p["id"]) in cat))
    summ = dict(arm=ARM, never_below_d=never_lower)
    for k in ("i", "m"):
        for incat in (True, False):
            R_ = [r for r in rows if r["type"] == k and r["category"] == incat]
            ch = [r for r in R_ if r["new"] - r["d"] > 1e-6]
            summ[f"{k}/{'category' if incat else 'other'}"] = dict(
                n=len(R_), raised=len(ch), raised_to_ge_0_9=sum(r["new"] >= 0.9 for r in ch),
                median_rise=float(np.median([r["new"] - r["d"] for r in ch])) if ch else None)
    (d / "check.json").write_text(json.dumps(dict(summary=summ, rows=rows), indent=1))
    print(json.dumps(summ, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("export", "register", "check"))
    ap.add_argument("--stems", nargs="*")
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "export":
        export(a.stems, a.out, a.workers)
    elif a.cmd == "register":
        register(a.out)
    else:
        check(a.out)


if __name__ == "__main__":
    main()
