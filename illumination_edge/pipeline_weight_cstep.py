#!/usr/bin/env python3
"""Pipeline study: the three c-based step arms of the owner's final reopening (DECISIONS deviation 9a6d23a, 2026-12-15).
Each arm is a pooled-rule arm: the base arm's final relaxation map (after its fusion un-relaxation) through the soft step
registered for e_step (888b9a8), r0 = 0.5, k = 8. log_chromaticity env, label-free:

    illumination_edge/run.sh pipeline_weight_cstep.py selfcheck                      # the step = e_step's, bit for bit
    illumination_edge/run.sh pipeline_weight_cstep.py export   --arm c_fuse_q02_step ... [--workers 6]   # all80
    illumination_edge/run.sh pipeline_weight_cstep.py register --arm c_fuse_q02_step ...                 # manifest; pin it

    r' = 0.95 * sigmoid(k (r - r0)) / sigmoid(k (0.95 - r0)), clipped to [0, 0.95]       (888b9a8, verbatim)
    r  = the base arm's registered R: c_fuse_q02, c_fcomb_q02 or c_fcomb_q05 (pinned manifests; train images their fold
         model's R, val the all-60 refit's, as the base arm).
Computed in float64 from the base arm's float32 R, stored float32. Everything else as the base arm (configuration 3's
shaping, g_none, r_frozen, first-derivative loss). Images: all80 (60 train + 20 val).

Gates per image, before an R is written:
  - the base R is the file its pinned manifest lists (WE.registered_R, a SHA-256 check), and the configuration's input
    manifest hash is the base arm's pinned one;
  - the remap is monotone non-decreasing in r on the image, r' lies in [0, 0.95], and |r'(0.95) - 0.95| <= 1e-7.
selfcheck: this file's step applied to e_sobel_cont's registered R on screen12 equals e_step_r05_k08's registered R
exactly (the step is e_step's, not a re-implementation that differs).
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

EP = C.CODEBASE / "edge_pipeline"
for p in (EP, EP / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import pipeline_bundles as PB  # noqa: E402
from edge_pipeline import weight_export as WE  # noqa: E402

BASE = {"c_fuse_q02_step": "c_fuse_q02", "c_fcomb_q02_step": "c_fcomb_q02", "c_fcomb_q05_step": "c_fcomb_q05"}
TOP = 0.95


def cfg_path(arm):
    return PB.CFG_DIR / "weights" / f"{arm}.json"


def imageset(name):
    return json.loads((PB.CFG_DIR / "imagesets.json").read_text())["sets"][name]


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def step(r, r0, k):
    """The owner's soft step (pipeline_weight_estep.step at 888b9a8, verbatim), float64."""
    r = np.asarray(r, np.float64)
    return np.clip(TOP * sig(k * (r - r0)) / sig(k * (TOP - r0)), 0.0, TOP)


def R_of(stem, p):
    base = p["base_arm"]
    b_cfg = WE.load_weight_config(cfg_path(base))
    if p["inputs"][base]["manifest_sha256"] != b_cfg["reference"]["manifest_sha256"]:
        raise SystemExit(f"{base}: the configuration's input manifest is not the base arm's pinned one")
    r = WE.registered_R(b_cfg, stem)
    if r is None:
        raise SystemExit(f"{stem}: {base}'s registered R file missing or not the listed one")
    r0, k = float(p["step"]["r0"]), float(p["step"]["k"])
    R64 = step(r, r0, k)
    R = R64.astype(np.float32)
    o = np.argsort(r, axis=None, kind="stable")
    mono = bool(np.all(np.diff(R64.reshape(-1)[o]) >= 0))
    top = float(step(TOP, r0, k))
    gates = dict(base_registered=True, monotone=mono, in_range=bool(R.min() >= 0 and R.max() <= np.float32(TOP)),
                 top_maps_to_0_95=abs(top - TOP) <= 1e-7, r_prime_at_0=float(step(0.0, r0, k)),
                 sum_R_ratio_to_base=float(R64.sum() / max(float(r.astype(np.float64).sum()), 1e-12)),
                 px_ge_0_5=int((R >= 0.5).sum()), base_px_ge_0_5=int((r >= 0.5).sum()),
                 base_px_gt_0_95=int((r > TOP).sum()), base_max=float(r.max()))
    if not all(v for v in gates.values() if isinstance(v, bool)):
        raise SystemExit(f"{stem}: gate failed {gates}")
    return R, gates


def one(job):
    arm, stem, out = job
    cv2.setNumThreads(1)
    t0 = time.time()
    cfg = WE.load_weight_config(cfg_path(arm), require_pinned=False)
    if cfg["params"]["base_arm"] != BASE[arm]:
        raise SystemExit(f"{arm}: base arm {cfg['params']['base_arm']} is not {BASE[arm]}")
    R, info = R_of(stem, cfg["params"])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{stem}.npz", R=R)
    (out / f"{stem}.json").write_text(json.dumps(dict(stem=stem, weight_config=WE.record(cfg), entry=WE.entry(R), info=info,
                                                      seconds=time.time() - t0,
                                                      code=dict(pipeline_weight_cstep=WE.sha(Path(__file__)))), indent=1, default=float))
    return stem, info


def out_dir(arm):
    d = PB.OUTW / arm
    if not str(d.resolve()).startswith(str(C.CODEBASE.resolve())):
        raise SystemExit(f"{d} resolves into another worktree ({d.resolve()})")
    return d


def export(arms, workers):
    stems = imageset("all80")
    for arm in arms:
        d = out_dir(arm)
        t0 = time.time()
        with ProcessPoolExecutor(min(workers, 8), mp_context=multiprocessing.get_context("spawn")) as ex:
            res = list(ex.map(one, [(arm, s, str(d)) for s in stems]))
        sr = [r[1]["sum_R_ratio_to_base"] for r in res]
        pr = [r[1]["px_ge_0_5"] / max(r[1]["base_px_ge_0_5"], 1) for r in res]
        print(json.dumps(dict(arm=arm, out=str(d), images=len(res), wall_s=round(time.time() - t0, 1),
                              r_prime_at_0=res[0][1]["r_prime_at_0"],
                              sum_R_ratio_to_base=[round(min(sr), 3), round(max(sr), 3)],
                              px_ge_0_5_ratio_to_base=[round(min(pr), 3), round(max(pr), 3)],
                              base_px_gt_0_95_total=sum(r[1]["base_px_gt_0_95"] for r in res))))


def register(arms):
    for arm in arms:
        cfg = WE.load_weight_config(cfg_path(arm), require_pinned=False)
        d = out_dir(arm)
        ent = {}
        for s in imageset("all80"):
            R = np.load(d / f"{s}.npz")["R"]
            rec = json.loads((d / f"{s}.json").read_text())
            if WE.entry(R) != rec["entry"] or rec["weight_config"]["param_hash"] != cfg["param_hash"]:
                raise SystemExit(f"{s}: file differs from its export record")
            ent[s] = dict(WE.entry(R), file_sha256=WE.sha(d / f"{s}.npz"))
        print(arm, "manifest SHA-256 to pin:", WE.write_manifest(cfg, ent, d / "manifest.json"))


def selfcheck():
    e_cfg = WE.load_weight_config(cfg_path("e_sobel_cont"))
    es = json.loads(cfg_path("e_step_r05_k08").read_text())
    ref = WE.CODEBASE / es["reference"]["manifest"]
    man = json.loads(ref.read_text())["images"]
    out = {}
    for s in imageset("screen12"):
        r = WE.registered_R(e_cfg, s)
        f = ref.parent / f"{s}.npz"
        if r is None or WE.sha(f) != man[s]["file_sha256"]:
            raise SystemExit(f"{s}: a registered file is not the listed one")
        mine = step(r, 0.5, 8.0).astype(np.float32)
        theirs = np.load(f)["R"]
        out[s] = bool(mine.dtype == theirs.dtype and np.array_equal(mine, theirs))
    print(json.dumps(dict(images=len(out), all_bit_identical=all(out.values()), per_image=out)))
    if not all(out.values()):
        raise SystemExit("selfcheck failed: this step differs from e_step_r05_k08's registered R")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("selfcheck", "export", "register"))
    ap.add_argument("--arm", nargs="+", choices=sorted(BASE))
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.cmd == "selfcheck":
        selfcheck()
    elif a.cmd == "export":
        export(a.arm, a.workers)
    else:
        register(a.arm)


if __name__ == "__main__":
    main()
