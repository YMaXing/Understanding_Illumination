#!/usr/bin/env python3
"""Phase 7g Part D runs (torch env; METRICS.md "Phase 7g" and the PINNED band). Reads no labels.

    taskset -c 0-3 training/run.sh tools/phase7g_runs.py [--configs RULE:D:MODE ...] [--stems six|all|a,b,...]

RULE ∈ illum_only (reference), Va, Vb; D ∈ {16, 32}; MODE ∈ clip (region-clipped strips, ±4 px fallback), trunc
(truncation only). Default: the 8 registered configurations. Loss S + 3·C (deep strips) + δQ + ηE, no anchor; a·n + grey;
s 0.25, tol 1e-3, cap 30,000, snapshots 10k/20k/30k. Resumable. Writes outputs/phase7g/runs/<cfg>/<stem>.npz/.json,
snaps/, and the sample points (positions, kinds, weights) per run.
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
from training import strips as ST  # noqa: E402

SIX = ["acharya_mrudula_048", "acharya_mrudula_072", "acharya_mrudula_073", "taiwei_cui_075", "taiwei_cui_080", "visaria_keval_037"]
OUT = CM.OUT / "phase7g"
SIGMA = CM.EDGE / "outputs" / "phase7g" / "sigma"
SIDE = {"Va": "illum_only_regions_v1_adaptive", "Vb": "illum_only_regions_v1_scorerelax_fpr0.1_adaptive",
            "Va16": "illum_only_regions_v1_adaptive_cap16", "Vb16": "illum_only_regions_v1_scorerelax_fpr0.1_adaptive_cap16"}
DEFAULT = [("illum_only", 16, "clip"), ("illum_only", 32, "clip"), ("Va", 16, "clip"), ("Va", 32, "clip"), ("Vb", 16, "clip"),
           ("Vb", 32, "clip"), ("Va", 32, "trunc"), ("Vb", 32, "trunc")]


def cfg_name(rule, D, mode):
    return f"{rule}__D{D}__{mode}"


def cutoffs(rule, stem, b):
    if rule == "illum_only":                                    # the reference band: cut-off r0 + 3 sigma = 5
        return {int(c): 5.0 for c in np.unique(b["graph"]["step_contour_id"][b["graph"]["src_step"]])}
    d = json.loads((SIGMA / SIDE[rule] / f"{stem}.json").read_text())
    if d["bundle_json_sha256"] != CM.sha256(MI.RULES[rule] / f"{stem}.json"):
        raise SystemExit(f"{rule}/{stem}: band sidecar does not match the bundle")
    return {int(k): float(v) + 2.0 for k, v in d["r"].items()}          # addendum 2: cut-off r + 2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", default=None)
    ap.add_argument("--stems", default="six")
    ap.add_argument("--depth", type=int, default=None, help="Phase 7g addendum: the depth that passed Part C")
    ap.add_argument("--addendum4", action="store_true")
    ap.add_argument("--out", default=None, help="Phase 7l: runs directory per configuration (default outputs/phase7g/runs/<cfg>)")
    ap.add_argument("--cap", type=int, default=30000, help="Phase 7l Part F: the iteration cap (default 30,000)")
    ap.add_argument("--snaps", type=int, nargs="+", default=None, help="Phase 7l Part F: snapshot iterations (default pd_mat.SNAPS)")
    a = ap.parse_args()
    if a.snaps is not None:
        PM.SNAPS = tuple(a.snaps)
    rdir = (lambda c: OUT / "runs" / cfg_name(*c)) if a.out is None else (lambda c: Path(a.out))
    torch.manual_seed(0)
    if a.configs is None and a.addendum4:                       # addendum 4: band {30, 16} × relax {V-a, V-b} × strips {clip, trunc}, D 32
        a.configs = [f"{r}:32:{m}" for r in ("Va", "Vb", "Va16", "Vb16") for m in ("clip", "trunc")]
    if a.configs is None and a.depth is not None:
        a.configs = [f"illum_only:{a.depth}:clip", f"Va:{a.depth}:clip", f"Vb:{a.depth}:clip", f"Va:{a.depth}:trunc", f"Vb:{a.depth}:trunc"]
    cfgs = DEFAULT if a.configs is None else [(c.split(":")[0], int(c.split(":")[1]), c.split(":")[2]) for c in a.configs]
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
            inp = ST.inputs_from_bundle(b, cutoffs(rule, stem, b), MI.theta(stem, b["w"].shape))
            for (_, D, mode) in todo:
                d = rdir((rule, D, mode))
                (d / "snaps").mkdir(parents=True, exist_ok=True)
                smp = ST.samples(inp, D, mode, extrapolate=True)          # Phase 7g addendum: edge-extrapolated reflectance
                np.savez_compressed(d / f"{stem}_samples.npz", cy=smp["cy"], cx=smp["cx"], kind=smp["kind"], omega=smp["omega"],
                                    n_plus=smp["n_plus"], n_minus=smp["n_minus"], depth_plus=smp["depth_plus"], depth_minus=smp["depth_minus"])
                P = PM.MatProblem(lI, b["n"].transpose(2, 0, 1), b["w"], b["eligible"], b["regions"], smp, 3.0, 0.0)
                snaps = []

                def snap(it, x64, c64, stem=stem, d=d, snaps=snaps):
                    np.savez_compressed(d / "snaps" / f"{stem}_it{it}.npz", x=x64.float().cpu().numpy())
                    snaps.append(it)
                t0 = time.time()
                r = PM.solve(P, s=0.25, tol=1e-3, cap=a.cap, snap=snap)
                if r["it"] not in snaps:
                    np.savez_compressed(d / "snaps" / f"{stem}_stop.npz", x=r["x"].float().cpu().numpy())
                np.savez_compressed(d / f"{stem}.npz", x=r["x"].float().cpu().numpy())
                k = smp["kind"]
                used = smp["omega"] > 0
                rec = dict(stem=stem, rule=rule, D=D, mode=mode, lam_c=3.0, it=r["it"], converged=r["converged"], gap_rel=r["gap"]["rel"],
                           parts=r["parts"], seconds=r["seconds"], compile_seconds=r["compile_seconds"], wall=time.time() - t0, snapshots=snaps,
                           stopped_at=r["it"], cap=a.cap, hist=r["hist"], samples=dict(total=int(len(k)), used=int(used.sum()), strip=int(((k == "strip") & used).sum()),
                                                            fallback=int(((k == "fallback") & used).sum()), dropped=int((k == "dropped").sum())),
                           content_hash=b["content_hash"], config_hash=b["config_hash"], env=env)
                (d / f"{stem}.json").write_text(json.dumps(rec, indent=1, default=float))
                print(cfg_name(rule, D, mode), stem, "it", r["it"], "conv" if r["converged"] else "    ", "gap %.2e" % r["gap"]["rel"],
                      "P %.5f" % r["parts"]["total"], "samples", rec["samples"], "%.0fs" % rec["wall"], flush=True)
                del P
            torch.cuda.empty_cache()
    print("done", flush=True)


if __name__ == "__main__":
    main()
