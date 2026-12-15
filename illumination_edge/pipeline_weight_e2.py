#!/usr/bin/env python3
"""Pipeline study: two exploratory smoothness-weight arms on the continuous Sobel base, arm e (owner, 2026-12-14;
outside the registered rule; lower priority than any rule arm's solves). log_chromaticity env, label-free:

    illumination_edge/run.sh pipeline_weight_e2.py export   --arm e_conf|e_cand [--stems S ...] [--workers 6]
    illumination_edge/run.sh pipeline_weight_e2.py register --arm e_conf|e_cand     # writes the manifest; pin its SHA-256

Arms (R = the relaxation map before shaping; weight = configuration 3's shaping, as every arm):
  e_conf  R = R_e * (1 - c_spread): arm e's relaxation times one minus the material confidence of arm d
          (fine NMS ridges, capveto, D0 3, s 1, coarse (coarse D0 2), spread sd 3; owner's choice of d's D0 over c's D0 4)
  e_cand  R = R_e,base * (1 - exp(-max(d - 4, 0)^2 / 18)): arm e's soft material factor shifted out by 4 px (the
          candidate's subtraction tolerance), so R = 0 for d <= 4 px and e's own taper beyond, with no jump.
          R_e,base = m * cos^460(theta) (e's relaxation before its material factor); d = the distance to the same m1 as
          e (thin_veto veto_w8_stageA m1: the candidate's material mask after the texture cap and the thin-dark-band veto)
Everything else as e. Gates per image, before an R is written:
  - e's relaxation recomputed here (pipeline_weights.R_e) equals e's registered R file within the export tolerance 1e-6;
  - e_cand's parts: R_e,base * (1 - exp(-d^2 / 18)) equals that R_e exactly (same operations), and e's relax self-check;
  - e_conf's confidence: R_d recomputed with it (pipeline_weights.R_d) equals d's registered R file within 1e-6.
"""

import argparse
import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import common as C
import confidence_sub as CF
import pipeline_weights as PW
import shadow_guards as SG
import sobel_base_run as SBR

EP = C.CODEBASE / "edge_pipeline"
for p in (EP, EP / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import pipeline_bundles as PB  # noqa: E402
from edge_pipeline import weight_export as WE  # noqa: E402

SB = SG.SB
ARMS = ("e_conf", "e_cand")
TOL = WE.R_TOL


def cfg_path(arm):
    return PB.CFG_DIR / "weights" / f"{arm}.json"


def registered(arm, stem):
    """A registered input arm's R (its configuration, pinned manifest and listed file checked)."""
    cfg = WE.load_weight_config(cfg_path(arm))
    R = WE.registered_R(cfg, stem)
    if R is None:
        raise SystemExit(f"{arm}/{stem}: registered R file missing or not the listed one")
    return R, cfg


def e_parts(stem, p):
    """R_e,base (m cos^460) and d, by pipeline_weights.R_e's own operations."""
    sb, mat = p["sobel"], p["material"]
    img = SB.load_rgb(SBR.img_path(stem))
    isdu = SB.load_isd(SBR.isd_path(stem), img.shape).astype(np.float64)
    isdu /= np.linalg.norm(isdu, axis=-1, keepdims=True)
    ch = SB.read_cache(SBR.CACHE, stem, int(sb["k"]))[0]
    fm = C.CODEBASE / mat["dir"] / f"{stem}.npz"
    d = C.dist_to(np.load(fm)[mat["key"]].astype(bool))
    v = ch["v"].reshape(-1, 3).astype(np.float64)
    vm = ch["vmag"].reshape(-1).astype(np.float64)
    n = isdu.reshape(-1, 3)
    vn = (v * n).sum(1)
    dp = np.linalg.norm(v - vn[:, None] * n, axis=1)
    th = np.arctan2(dp, np.abs(vn))
    m = vm ** 2 / (vm ** 2 + float(sb["gate_sigma"]) ** 2)
    base = m * np.cos(th) ** 460
    return base, d.reshape(-1).astype(np.float64), d.shape, WE.sha(fm)


def soft(dd, sd, shift):
    return 1 - np.exp(-np.maximum(dd - shift, 0.0) ** 2 / (2 * sd * sd))


def R_of(arm, stem, p):
    e_reg, e_cfg = registered("e_sobel_cont", stem)
    Re, einfo = PW.R_e(stem, e_cfg["params"])
    dRe = float(np.max(np.abs(Re.astype(np.float64) - e_reg)))
    gates = dict(e_recomputed_within_tol=dRe <= TOL, e_recomputed_max_abs=dRe, e_relax_selfcheck=bool(einfo["relax_selfcheck"]))
    if arm == "e_conf":
        d_reg, d_cfg = registered("d_soft_conf", stem)
        if p["confidence"] != d_cfg["params"]["confidence"]:
            raise SystemExit("e_conf: the confidence is not arm d's registered one")
        D = SG.image_data(stem)
        Rr, rgates, _ = CF.ridge_inputs(stem, D)
        Rd, _ = PW.R_d(stem, Rr, d_cfg["params"])
        dRd = float(np.max(np.abs(Rd.astype(np.float64) - d_reg)))
        cs = PW.conf_map(Rr, p["confidence"])
        R = (Re.astype(np.float64) * (1 - cs)).astype(np.float32)
        gates.update(d_recomputed_within_tol=dRd <= TOL, d_recomputed_max_abs=dRd, ridge_gates=rgates)
    else:
        base, dd, shp, fsha = e_parts(stem, e_cfg["params"])
        sd = float(p["material"]["sd"])
        same = np.array_equal(np.nan_to_num(base * soft(dd, sd, 0.0)).reshape(shp).astype(np.float32), Re)
        R = np.nan_to_num(base * soft(dd, sd, float(p["material"]["shift_px"]))).reshape(shp).astype(np.float32)
        gates.update(parts_reproduce_e_exactly=bool(same), cand_m1=fsha, zero_within_shift=bool((R.reshape(-1)[dd <= p["material"]["shift_px"]] == 0).all()))
    ok = all(v for k, v in gates.items() if isinstance(v, bool))
    if not ok:
        raise SystemExit(f"{arm}/{stem}: gate failed {gates}")
    return R, gates


def one(job):
    arm, stem, out = job
    cv2.setNumThreads(1)
    t0 = time.time()
    cfg = WE.load_weight_config(cfg_path(arm), require_pinned=False)
    R, info = R_of(arm, stem, cfg["params"])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{stem}.npz", R=R)
    (out / f"{stem}.json").write_text(json.dumps(dict(stem=stem, weight_config=WE.record(cfg), entry=WE.entry(R), info=info,
                                                      seconds=time.time() - t0,
                                                      code=dict(pipeline_weight_e2=WE.sha(Path(__file__)),
                                                                pipeline_weights=WE.sha(Path(PW.__file__)))), indent=1, default=float))
    return stem, info


def out_dir(arm):
    d = PB.OUTW / arm
    if not str(d.resolve()).startswith(str(C.CODEBASE.resolve())):
        raise SystemExit(f"{d} resolves into another worktree ({d.resolve()})")
    return d


def export(arm, stems, workers):
    stems = stems or PB.all80()
    d = out_dir(arm)
    t0 = time.time()
    with ProcessPoolExecutor(min(workers, 8), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(one, [(arm, s, str(d)) for s in stems]))
    worst = max(r[1]["e_recomputed_max_abs"] for r in res)
    print(json.dumps(dict(arm=arm, out=str(d), images=len(res), wall_s=time.time() - t0, e_recomputed_max_abs=worst), indent=1))


def register(arm):
    cfg = WE.load_weight_config(cfg_path(arm), require_pinned=False)
    d = out_dir(arm)
    ent = {}
    for s in PB.all80():
        R = np.load(d / f"{s}.npz")["R"]
        rec = json.loads((d / f"{s}.json").read_text())
        if WE.entry(R) != rec["entry"] or rec["weight_config"]["param_hash"] != cfg["param_hash"]:
            raise SystemExit(f"{s}: file differs from its export record")
        ent[s] = dict(WE.entry(R), file_sha256=WE.sha(d / f"{s}.npz"))
    print(arm, "manifest SHA-256 to pin:", WE.write_manifest(cfg, ent, d / "manifest.json"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("export", "register"))
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--stems", nargs="*")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.cmd == "export":
        export(a.arm, a.stems, a.workers)
    else:
        register(a.arm)


if __name__ == "__main__":
    main()
