#!/usr/bin/env python3
"""Pipeline study: exploratory arm e_step (owner, 2026-12-15; outside the registered rule; queued behind c_fcomb_q02 /
q05). Arm e's final relaxation (after its material factor), remapped by a soft step. log_chromaticity env, label-free:

    illumination_edge/run.sh pipeline_weight_estep.py export   --arm e_step_r03_k08 ... [--workers 6]   # screen12
    illumination_edge/run.sh pipeline_weight_estep.py register --arm e_step_r03_k08 ...                 # manifest; pin it

    r' = 0.95 * sigmoid(k (r - r0)) / sigmoid(k (0.95 - r0)), clipped to [0, 0.95]
    r  = arm e's registered R (e_sobel_cont, pinned manifest 5c412c13...); grid r0 in {0.3, 0.5}, k in {8, 16}.
Computed in float64 from e's float32 R, stored float32. Everything else as e (configuration 3's shaping, g_none,
r_frozen, first-derivative loss). Images: the 12 screening images (imagesets.json screen12) only.

Gates per image, before an R is written:
  - e's R is the file its pinned manifest lists (WE.registered_R), and e recomputed here (pipeline_weights.R_e) equals
    it within the export tolerance 1e-6;
  - the remap is monotone non-decreasing in r on the image (sorted r gives sorted r'), r' lies in [0, 0.95], and
    r' at r = 0.95 is 0.95 to float32 precision (|r'(0.95) - 0.95| <= 1e-7, checked on the scalar).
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
import pipeline_weights as PW

EP = C.CODEBASE / "edge_pipeline"
for p in (EP, EP / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import pipeline_bundles as PB  # noqa: E402
from edge_pipeline import weight_export as WE  # noqa: E402

ARMS = ("e_step_r03_k08", "e_step_r03_k16", "e_step_r05_k08", "e_step_r05_k16")
TOL = WE.R_TOL
TOP = 0.95


def cfg_path(arm):
    return PB.CFG_DIR / "weights" / f"{arm}.json"


def screen12():
    return json.loads((PB.CFG_DIR / "imagesets.json").read_text())["sets"]["screen12"]


def stems_of(setname):
    """screen12 (the first registration, 888b9a8) or all80 (owner's val-20 go, 2026-12-15 08:18; r05_k08 only)."""
    return screen12() if setname == "screen12" else PB.all80()


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def step(r, r0, k):
    """The owner's soft step on e's relaxation, float64."""
    r = np.asarray(r, np.float64)
    return np.clip(TOP * sig(k * (r - r0)) / sig(k * (TOP - r0)), 0.0, TOP)


def R_of(stem, p):
    e_cfg = WE.load_weight_config(cfg_path("e_sobel_cont"))
    if p["inputs"]["e_sobel_cont"]["manifest_sha256"] != e_cfg["reference"]["manifest_sha256"]:
        raise SystemExit("e_step: e's manifest is not the pinned one")
    e_reg = WE.registered_R(e_cfg, stem)
    if e_reg is None:
        raise SystemExit(f"{stem}: e's registered R file missing or not the listed one")
    Re, einfo = PW.R_e(stem, e_cfg["params"])
    dRe = float(np.max(np.abs(Re.astype(np.float64) - e_reg)))
    r0, k = float(p["step"]["r0"]), float(p["step"]["k"])
    R64 = step(e_reg, r0, k)
    R = R64.astype(np.float32)
    o = np.argsort(e_reg, axis=None, kind="stable")
    mono = bool(np.all(np.diff(R64.reshape(-1)[o]) >= 0))
    top = float(step(TOP, r0, k))
    gates = dict(e_recomputed_within_tol=dRe <= TOL, e_recomputed_max_abs=dRe, e_relax_selfcheck=bool(einfo["relax_selfcheck"]),
                 monotone=mono, in_range=bool(R.min() >= 0 and R.max() <= np.float32(TOP)),
                 top_maps_to_0_95=abs(top - TOP) <= 1e-7, r_prime_at_0=float(step(0.0, r0, k)),
                 sum_R_ratio_to_e=float(R64.sum() / max(float(e_reg.astype(np.float64).sum()), 1e-12)),
                 px_ge_0_5=int((R >= 0.5).sum()), e_px_ge_0_5=int((e_reg >= 0.5).sum()))
    if not all(v for v in gates.values() if isinstance(v, bool)):
        raise SystemExit(f"{stem}: gate failed {gates}")
    return R, gates


def one(job):
    arm, stem, out = job
    cv2.setNumThreads(1)
    t0 = time.time()
    cfg = WE.load_weight_config(cfg_path(arm), require_pinned=False)
    R, info = R_of(stem, cfg["params"])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{stem}.npz", R=R)
    (out / f"{stem}.json").write_text(json.dumps(dict(stem=stem, weight_config=WE.record(cfg), entry=WE.entry(R), info=info,
                                                      seconds=time.time() - t0,
                                                      code=dict(pipeline_weight_estep=WE.sha(Path(__file__)),
                                                                pipeline_weights=WE.sha(Path(PW.__file__)))), indent=1, default=float))
    return stem, info


def out_dir(arm):
    d = PB.OUTW / arm
    if not str(d.resolve()).startswith(str(C.CODEBASE.resolve())):
        raise SystemExit(f"{d} resolves into another worktree ({d.resolve()})")
    return d


def export(arms, workers, setname="screen12"):
    stems = stems_of(setname)
    for arm in arms:
        d = out_dir(arm)
        t0 = time.time()
        with ProcessPoolExecutor(min(workers, 8), mp_context=multiprocessing.get_context("spawn")) as ex:
            res = list(ex.map(one, [(arm, s, str(d)) for s in stems]))
        print(json.dumps(dict(arm=arm, out=str(d), images=len(res), wall_s=round(time.time() - t0, 1),
                              e_recomputed_max_abs=max(r[1]["e_recomputed_max_abs"] for r in res),
                              r_prime_at_0=res[0][1]["r_prime_at_0"],
                              sum_R_ratio_to_e=[round(r[1]["sum_R_ratio_to_e"], 3) for r in res],
                              px_ge_0_5_ratio_to_e=[round(r[1]["px_ge_0_5"] / max(r[1]["e_px_ge_0_5"], 1), 3) for r in res])))


def register(arms, setname="screen12"):
    for arm in arms:
        cfg = WE.load_weight_config(cfg_path(arm), require_pinned=False)
        d = out_dir(arm)
        ent = {}
        for s in stems_of(setname):
            R = np.load(d / f"{s}.npz")["R"]
            rec = json.loads((d / f"{s}.json").read_text())
            if WE.entry(R) != rec["entry"] or rec["weight_config"]["param_hash"] != cfg["param_hash"]:
                raise SystemExit(f"{s}: file differs from its export record")
            ent[s] = dict(WE.entry(R), file_sha256=WE.sha(d / f"{s}.npz"))
        print(arm, "manifest SHA-256 to pin:", WE.write_manifest(cfg, ent, d / "manifest.json"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("export", "register"))
    ap.add_argument("--arm", nargs="+", required=True, choices=ARMS)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--set", choices=("screen12", "all80"), default="screen12")
    a = ap.parse_args()
    if a.set == "all80" and a.arm != ["e_step_r05_k08"]:
        raise SystemExit("--set all80: e_step_r05_k08 only (owner's val-20 go)")
    if a.cmd == "export":
        export(a.arm, a.workers, a.set)
    else:
        register(a.arm, a.set)


if __name__ == "__main__":
    main()
