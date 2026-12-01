#!/usr/bin/env python3
"""The solve stage of the end-to-end runner (edge_pipeline/tools/e2e_optimum.py; METRICS.md "Phase 7m, Part M").

    training/run.sh tools/e2e_solve.py --bundle-dir DIR --stem STEM --image IMAGE.tif --out WORKDIR

The per-image optimum exactly as tools/phase7l_runs.py solves it (its constants are imported, not restated): kind an_bg,
λ_m 1, q 0.95, δ 1e-4, η 1e-6, s 0.25, gap tolerance pd_solver.TOL, no alternation, at the frozen cap FROZEN_CAP =
20,000 (Part M ruling 1, METRICS.md "Part M rulings"; --cap overrides it, e.g. 40,000 to reproduce Part L's runs). The loss inputs are
training.common.loss_inputs on DIR's bundle; log I is the grader's loader (metrics core.io.load_image) on IMAGE.
Writes WORKDIR/<stem>_optimum.npz (x, c as the saved runs, plus log_R, log_L float32), <stem>_R.tiff and <stem>_L.tiff
(linear float32, RGB channel order as the image) and <stem>_optimum.json (as the saved runs' json, plus timings).
"""

import argparse
import json
import sys
import time
from pathlib import Path

t_start = time.time()
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402
from training import pd_fast as PF  # noqa: E402
from training import pd_param as PP  # noqa: E402
from training import pd_solver as PD  # noqa: E402
from phase7l_runs import DELTA, ETA, Q, S  # noqa: E402

LAM = 1.0
FROZEN_CAP = 20000
G3 = np.ones(3) / np.sqrt(3)


def solve_stem(bundle_dir, stem, image, out, cap=FROZEN_CAP, t_imp=0.0):
    """One image: solve, write the outputs, return the record. The test split is refused."""
    known = {r["stem"]: r for r in json.loads(CM.SPLIT_FILE.read_text())["images"]}
    if stem in known and known[stem]["split"] == "test":
        raise SystemExit(f"{stem} is in the network test split: refused")
    if not getattr(CM.assert_allowed, "_e2e", False):
        real_assert = CM.assert_allowed
        CM.assert_allowed = lambda s: real_assert(s) if s in known else None
        CM.assert_allowed._e2e = True
    out, image = Path(out), Path(image)
    t0 = time.time()
    torch.manual_seed(0)
    li = CM.loss_inputs(str(Path(bundle_dir).resolve()), stem)
    K, IO, cfg = CM.grader_modules()
    lI = IO.load_image(cfg, stem, path=image)["lI"]
    args = (lI.transpose(2, 0, 1), li["n"].transpose(2, 0, 1), li["w"], li["regions"], li["eligible"], Q, LAM, DELTA, ETA)
    Pf = PP.ParamProblem(*args, kind="an_bg", device="cuda", dtype=torch.float32)
    Pg = Pp = PP.ParamProblem(*args, kind="an_bg", device="cuda")
    t_setup = time.time() - t0
    r = PF.solve("an_bg", Pf, Pg, Pp, li["regions"], s=S, tol=PD.TOL, cap=cap, alt_every=None, snap=None)
    ob = Pg.objective(r["x"], r["ct"])
    x = r["x"].float().cpu().numpy()
    c = (r["ct"] * Pg.isq[:, None]).float().cpu().numpy()
    out.mkdir(parents=True, exist_ok=True)
    x64 = r["x"].double().cpu().numpy()
    logL = x64[0][..., None] * li["n"].astype(np.float64) + x64[1][..., None] * G3
    logR = lI - logL
    np.savez_compressed(out / f"{stem}_optimum.npz", x=x, c=c, log_R=logR.astype(np.float32), log_L=logL.astype(np.float32))
    import cv2
    for nm, v in (("R", logR), ("L", logL)):
        cv2.imwrite(str(out / f"{stem}_{nm}.tiff"), np.ascontiguousarray(np.exp(v).astype(np.float32)[..., ::-1]))
    rec = dict(stem=stem, model="an_bg", lam=LAM, q=Q, s=S, delta=DELTA, eta=ETA, cap=cap, it=r["it"], converged=r["converged"],
               gap_rel=r["gap"]["rel"], P_over_N=ob["total"], S=ob["S"], M=ob["M"], Q=ob["Q"], E=ob["E"],
               seconds=r["seconds"], compile_seconds=r["compile_seconds"], setup_seconds=t_setup, import_seconds=t_imp,
               config_hash=li["config_hash"], content_hash=li["content_hash"], env=CM.env_record("torch"))
    (out / f"{stem}_optimum.json").write_text(json.dumps(rec, indent=1, default=float))
    print(stem, "it", r["it"], "conv" if r["converged"] else "    ", "gap %.2e" % r["gap"]["rel"], "P/N %.6f" % ob["total"],
          "solve %.1fs compile %.1fs setup %.1fs" % (r["seconds"], r["compile_seconds"], t_setup), flush=True)
    del Pf, Pg, Pp
    torch.cuda.empty_cache()
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle-dir", required=True, type=Path)
    ap.add_argument("--stem", required=True)
    ap.add_argument("--image", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--cap", type=int, default=FROZEN_CAP)
    a = ap.parse_args()
    solve_stem(a.bundle_dir, a.stem, a.image, a.out, cap=a.cap, t_imp=time.time() - t_start)


if __name__ == "__main__":
    main()
