#!/usr/bin/env python3
"""Phase 7f runs (torch env; METRICS.md "Phase 7f"). Reads no labels.

    taskset -c 0-3 training/run.sh tools/phase7f_runs.py --stage 1
    taskset -c 0-3 training/run.sh tools/phase7f_runs.py --configs RULE:LC:LA:EPS [...] --stems all|six
    (RULE ∈ illum_only, fpr0.05, fpr0.1, b_v1; EPS is ignored when LA = 0)

a·n + grey, δ 1e-4, η 1e-6, s 0.25, tolerance 1e-3, cap 30,000; snapshots at 10k, 20k, 30k (or the stop). Resumable.
Writes outputs/phase7f/runs/<config>/<stem>.npz (x, c) + .json and snaps/; sample points cached in outputs/phase7f/samples.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training import common as CM  # noqa: E402
from training import matinputs as MI  # noqa: E402
from training import pd_mat as PM  # noqa: E402

SIX = ["acharya_mrudula_048", "acharya_mrudula_072", "acharya_mrudula_073", "taiwei_cui_075", "taiwei_cui_080", "visaria_keval_037"]
OUT = CM.OUT / "phase7f"
STAGE1 = [(rule, lc, la, e) for rule in ("illum_only", "fpr0.05", "fpr0.1") for lc in (1.0, 3.0, 10.0)
          for (la, e) in ((0.0, 0.0), (0.1, 0.3), (0.1, 0.5), (1.0, 0.3), (1.0, 0.5))]


def cfg_name(rule, lc, la, e):
    return f"{rule}__lc{lc:g}__la{la:g}__e{(e if la > 0 else 0):g}"


def get_samples(rule, stem, b):
    f = OUT / "samples" / rule / f"{stem}.npz"
    if f.exists():
        z = np.load(f)
        return {k: z[k] for k in z.files}
    s = MI.samples(b, MI.theta(stem, b["w"].shape))
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, **{k: np.asarray(v) for k, v in s.items()})
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", type=int, default=None)
    ap.add_argument("--configs", nargs="+", default=None)
    ap.add_argument("--stems", default="six")
    ap.add_argument("--out", default=None, help="Phase 7l Part J: one runs directory for the (single) configuration")
    a = ap.parse_args()
    rdir = (lambda c: OUT / "runs" / cfg_name(*c)) if a.out is None else (lambda c: Path(a.out))
    torch.manual_seed(0)
    cfgs = STAGE1 if a.stage == 1 else [tuple([c.split(":")[0]] + [float(v) for v in c.split(":")[1:]]) for c in a.configs]
    stems = SIX if a.stems == "six" else CM.stems("train") + CM.stems("val") if a.stems == "all" else a.stems.split(",")
    env = CM.env_record("torch")
    for rule in dict.fromkeys(c[0] for c in cfgs):
        for stem in stems:
            CM.assert_allowed(stem)
            todo = [c for c in cfgs if c[0] == rule and not (rdir(c) / f"{stem}.json").exists()]
            if not todo:
                continue
            b = MI.read(rule, stem)
            lI = CM.log_I(stem).transpose(2, 0, 1)
            smp = get_samples(rule, stem, b)
            for c in todo:
                _, lc, la, e = c
                d = rdir(c)
                (d / "snaps").mkdir(parents=True, exist_ok=True)
                P = PM.MatProblem(lI, b["n"].transpose(2, 0, 1), b["w"], b["eligible"], b["regions"], smp, lc, la, eps_dz=(e if la > 0 else 0.3))
                snaps = []

                def snap(it, x64, c64, stem=stem, d=d, snaps=snaps):
                    np.savez_compressed(d / "snaps" / f"{stem}_it{it}.npz", x=x64.float().cpu().numpy(), c=c64.float().cpu().numpy())
                    snaps.append(it)
                t0 = time.time()
                r = PM.solve(P, s=0.25, tol=1e-3, cap=30000, snap=snap)
                if r["it"] not in snaps:
                    np.savez_compressed(d / "snaps" / f"{stem}_stop.npz", x=r["x"].float().cpu().numpy(), c=r["c"].float().cpu().numpy())
                np.savez_compressed(d / f"{stem}.npz", x=r["x"].float().cpu().numpy(), c=r["c"].float().cpu().numpy())
                ang = np.asarray(smp["angle_cached_vs_fitted_deg"])
                rec = dict(stem=stem, rule=rule, lam_c=lc, lam_a=la, eps_dz=(e if la > 0 else None), it=r["it"], converged=r["converged"],
                           gap_rel=r["gap"]["rel"], parts=r["parts"], seconds=r["seconds"], compile_seconds=r["compile_seconds"], wall=time.time() - t0,
                           snapshots=snaps, stopped_at=r["it"], samples=dict(points=int(smp["n_points"]), weighted=int(smp["n_weighted"]),
                                                                            fallback=int(smp["n_fallback"]), used=P.S),
                           normal_angle_cached_vs_fitted=dict(median=float(np.median(ang)) if len(ang) else None,
                                                              p90=float(np.percentile(ang, 90)) if len(ang) else None,
                                                              share_gt45=float((ang > 45).mean()) if len(ang) else None),
                           blocks=P.K, regions=P.R, content_hash=b["content_hash"], config_hash=b["config_hash"], env=env)
                (d / f"{stem}.json").write_text(json.dumps(rec, indent=1, default=float))
                print(cfg_name(*c), stem, "it", r["it"], "conv" if r["converged"] else "    ", "gap %.2e" % r["gap"]["rel"],
                      "P %.5f" % r["parts"]["total"], "%.0fs" % rec["wall"], flush=True)
                del P
            torch.cuda.empty_cache()
    print("done", flush=True)


if __name__ == "__main__":
    main()
