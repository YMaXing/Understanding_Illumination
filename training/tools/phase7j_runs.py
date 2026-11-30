#!/usr/bin/env python3
"""Phase 7j Part D runs (torch env; METRICS.md "Phase 7j"). Reads no labels.

    taskset -c 0-3 training/run.sh tools/phase7j_runs.py [--rules nb light comb] [--stems six|all]

Revised continuity (training/training/patches7j.py): narrow band, patches at the farthest usable of {4, 8, 12,
min(3σ_b, 24)} px, weight r·(1 − m_eff) with the score-v4 shadow-like override. σ_b by the Phase 7g addendum-2 penumbra fit
for every step contour ≥ 16 px, on the mean over channels of the grader's ℓI. λ_c 3, a·n + grey, no anchor, cap 30,000,
snapshots 10k/20k/30k. Resumable. Writes outputs/phase7j/runs/<rule>/<stem>.npz/.json, snaps/, and the sample records.
"""

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training import common as CM  # noqa: E402
from training import matinputs as MI  # noqa: E402
from training import patches7j as P7J  # noqa: E402
from training import pd_mat as PM  # noqa: E402
from training import strips as ST  # noqa: E402

SIX = ["acharya_mrudula_048", "acharya_mrudula_072", "acharya_mrudula_073", "taiwei_cui_075", "taiwei_cui_080", "visaria_keval_037"]
OUT = CM.OUT / "phase7j"
MARKS = MI.PREP / "phase8j" / "marks_v4"


def penumbra():
    spec = importlib.util.spec_from_file_location("ep_penumbra", CM.EDGE / "edge_pipeline" / "penumbra.py")
    PN = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(PN)
    return PN


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rules", nargs="+", default=["nb", "light", "comb"])
    ap.add_argument("--stems", default="six")
    a = ap.parse_args()
    torch.manual_seed(0)
    PN = penumbra()
    stems = SIX if a.stems == "six" else CM.stems("train") + CM.stems("val") if a.stems == "all" else a.stems.split(",")
    env = CM.env_record("torch")
    for stem in stems:
        CM.assert_allowed(stem)
        todo = [r for r in a.rules if not (OUT / "runs" / r / f"{stem}.json").exists()]
        if not todo:
            continue
        lI = CM.log_I(stem)
        z = np.load(MARKS / f"{stem}.npz")
        marks5 = set(z["ids"][z["marks_0.05"]].tolist())
        sig_cache = None
        for rule in todo:
            d = OUT / "runs" / rule
            (d / "snaps").mkdir(parents=True, exist_ok=True)
            b = MI.read(rule, stem)
            th = MI.theta(stem, b["w"].shape)
            inp = ST.inputs_from_bundle(b, {}, th)
            if sig_cache is None:                                   # contours and the image are the same in every bundle
                CT = ST._contours()
                brs, _ = CT.branches(inp["step_mask"])
                longc = {int(c) for c in np.unique(inp["contour_map"][inp["contour_map"] >= 0]) if inp["contour_len"][c] >= 16}
                sig_cache = PN.contour_sigma_b(lI.astype(np.float64).mean(-1), brs, inp["contour_map"], longc, th)
            smp = P7J.samples(inp, sig_cache, marks5, lI.astype(np.float64), b["n"].astype(np.float64))
            np.savez_compressed(d / f"{stem}_samples.npz", **{k: smp[k] for k in ("cy", "cx", "contour", "omega", "override", "resid", "dropped",
                                                                                  "off_plus", "off_minus", "ip", "im")})
            P = PM.MatProblem(lI.transpose(2, 0, 1), b["n"].transpose(2, 0, 1), b["w"], b["eligible"], b["regions"], smp, 3.0, 0.0)
            snaps = []

            def snap(it, x64, c64, stem=stem, d=d, snaps=snaps):
                np.savez_compressed(d / "snaps" / f"{stem}_it{it}.npz", x=x64.float().cpu().numpy())
                snaps.append(it)
            t0 = time.time()
            r = PM.solve(P, s=0.25, tol=1e-3, cap=30000, snap=snap)
            if r["it"] not in snaps:
                np.savez_compressed(d / "snaps" / f"{stem}_stop.npz", x=r["x"].float().cpu().numpy())
            np.savez_compressed(d / f"{stem}.npz", x=r["x"].float().cpu().numpy())
            used = smp["omega"] > 0
            rec = dict(stem=stem, rule=rule, it=r["it"], converged=r["converged"], gap_rel=r["gap"]["rel"], parts=r["parts"], seconds=r["seconds"],
                       compile_seconds=r["compile_seconds"], wall=time.time() - t0, snapshots=snaps, stopped_at=r["it"],
                       samples=dict(total=int(len(used)), used=int(used.sum()), dropped=int(smp["dropped"].sum()), override=int(smp["override"].sum())),
                       content_hash=b["content_hash"], config_hash=b["config_hash"], env=env)
            (d / f"{stem}.json").write_text(json.dumps(rec, indent=1, default=float))
            print(rule, stem, "it", r["it"], "conv" if r["converged"] else "    ", "gap %.2e" % r["gap"]["rel"], "P %.5f" % r["parts"]["total"],
                  rec["samples"], "%.0fs" % rec["wall"], flush=True)
            del P
            torch.cuda.empty_cache()
    print("done", flush=True)


if __name__ == "__main__":
    main()
