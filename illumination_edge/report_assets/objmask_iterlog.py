"""SAM 3 outline follow-up, Step 1b (iteration log): re-runs of the stored configuration 3 and split-alone solves with
region means logged every 500 iterations (owner 2026-12-15; registered in METRICS.md, Diagnostics, "SAM 3 outline
follow-up"; torch env, GPU; the training code is not modified):

    <Project>/codebase/training/run.sh <abs path of this file>

Runs: gade_surabhi_008 (dark_grey_car) and amir_adnan_037 (blue_car, control), each with the stored regions ("stored") and
the t 0.5, shift 0 split ("split"): 4 runs. Inputs exactly as e2e_solve.solve_stem (the stored bundle's loss inputs, regions
replaced for "split", the canonical image, q 0.95, lam 1, delta, eta, s, tolerance and the 20,000 cap). pd_fast.SNAPS is
set to every 500 iterations in this process only. At each snapshot: log L = x0 n + x1 g, log R = lI - log L; per region
with >= 50 eligible pixels inside the instance (the object's best SAM 3 instance at score >= 0.5), the mean log R per
channel over its eligible pixels and its anchor c. Parity: the final iterate's log R against the stored solve's.
Writes OUT/objmask/followup/iterlog/<stem>_<run>.json. GPU wait: mt_common.yield_gpu.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402

sys.path.insert(0, str(MT.CB / "training"))
sys.path.insert(0, str(MT.CB / "training" / "tools"))
import e2e_solve as ES  # noqa: E402

CANON = MT.CB / "training" / "outputs" / "phase7m" / "M" / "e2e_cfg3"
RUNS = [("gade_surabhi_008", "dark_grey_car"), ("amir_adnan_037", "blue_car")]
OM = MT.OUT / "objmask"


def main():
    import torch
    from training import pd_fast as PF
    from training import pd_param as PP
    from training import pd_solver as PD
    CM = ES.CM
    PF.SNAPS = tuple(range(500, ES.FROZEN_CAP + 1, 500))
    od = OM / "followup" / "iterlog"
    od.mkdir(parents=True, exist_ok=True)
    chk = json.loads((OM / "check" / "sam3" / "check.json").read_text())
    for stem, obj in RUNS:
        MT.split_guard(stem)
        k = chk[f"{stem}/{obj}"]["t0.5"]["best"]
        mask = np.load(OM / "masks" / "sam3" / f"{stem}.npz")["masks"][k]
        for run in ("stored", "split"):
            f = od / f"{stem}_{run}.json"
            if f.exists():
                print("skip (done)", stem, run, flush=True)
                continue
            MT.yield_gpu()
            img = CANON / stem / "images" / f"{stem}.tif"
            assert MT.sha(img) == MT.sha(MT.image_path(stem)), stem
            torch.manual_seed(0)
            li = CM.loss_inputs(str(MT.bundle_dir("cfg3", stem).resolve()), stem)
            regions = li["regions"] if run == "stored" else np.load(OM / "work" / "t0.5_s+0" / f"{stem}_regions.npz")["regions"].astype(np.int64)
            K, IO, cfg = CM.grader_modules()
            lI = IO.load_image(cfg, stem, path=img)["lI"]
            args = (lI.transpose(2, 0, 1), li["n"].transpose(2, 0, 1), li["w"], regions, li["eligible"], ES.Q, ES.LAM, ES.DELTA, ES.ETA)
            Pf = PP.ParamProblem(*args, kind="an_bg", device="cuda", dtype=torch.float32)
            Pg = PP.ParamProblem(*args, kind="an_bg", device="cuda")
            elig = li["eligible"].astype(bool)
            uniq = np.unique(regions[elig])
            sel = []
            for g in np.unique(regions[mask & elig]):
                rm = (regions == g) & elig
                if int((rm & mask).sum()) >= 50:
                    sel.append((int(g), int(np.searchsorted(uniq, g)), rm))
            n = li["n"].astype(np.float64)
            series = {str(g): dict(it=[], mean_logR=[], c=[]) for g, _, _ in sel}

            def snap(it, x64, c64):
                xn = x64.cpu().numpy()
                lL = xn[0][..., None] * n + xn[1][..., None] * ES.G3
                lR = lI - lL
                cc = c64.cpu().numpy()
                for g, i, rm in sel:
                    s = series[str(g)]
                    s["it"].append(it)
                    s["mean_logR"].append(lR[rm].mean(0).tolist())
                    s["c"].append(cc[i].tolist())
            t0 = time.time()
            r = PF.solve("an_bg", Pf, Pg, Pg, regions, s=ES.S, tol=PD.TOL, cap=ES.FROZEN_CAP, alt_every=None, snap=snap)
            x64 = r["x"].double().cpu().numpy()
            lR = lI - (x64[0][..., None] * n + x64[1][..., None] * ES.G3)
            ref = np.load((MT.stored_run("cfg3", stem) if run == "stored" else OM / "solves" / "t0.5_s+0" / stem) / f"{stem}_optimum.npz")["log_R"].astype(np.float64)
            drift = {}
            for g, _, _ in sel:
                s = series[str(g)]
                its = np.array(s["it"])
                mr = np.array(s["mean_logR"])
                if len(its) and its[-1] == ES.FROZEN_CAP and 16000 in its:
                    dlt = mr[-1] - mr[list(its).index(16000)]
                    drift[str(g)] = dict(delta_16k_20k=dlt.tolist(), drifting=bool(np.abs(dlt).max() > 0.02))
                else:
                    drift[str(g)] = dict(delta_16k_20k=None, drifting=None, note=f"stopped at {int(its[-1]) if len(its) else 0}")
            rec = dict(stem=stem, object=obj, run=run, instance=int(k), it=r["it"], converged=r["converged"], gap_rel=r["gap"]["rel"],
                       parity_max_abs_dlogR=float(np.abs(lR - ref).max()), seconds=time.time() - t0, regions=series, drift=drift)
            f.write_text(json.dumps(rec, indent=1, default=float))
            print(stem, run, "it", r["it"], "gap %.2e" % r["gap"]["rel"], "parity %.1e" % rec["parity_max_abs_dlogR"],
                  "drifting", sum(1 for v in drift.values() if v["drifting"]), "of", len(drift), flush=True)
            del Pf, Pg
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
