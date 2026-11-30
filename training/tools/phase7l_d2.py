#!/usr/bin/env python3
"""Phase 7l D2 (torch env; METRICS.md "Amendment to Phase 7l"): D1 (Phase 7g Vb__D32__clip, as tools/phase7g_runs.py) plus
the group-level anchor term λ_g·G, λ_g = 1, on all 80. Reads no labels.

    taskset -c 0-3 training/run.sh tools/phase7l_d2.py [--stems a,b,...]

Groups: edge_pipeline/outputs/phase7l/linking/<stem>.npz region_group (index = S2 region id; tools/phase7l_linking.py).
Blocks: one per S2 region of regions v1 (its eligible pixels: not band, sky, saturated, small); the S2 map of the Vb
bundle is checked equal to the working_default_regions_v1 bundle's (the map the linking used). The continuity samples,
λ_c 3, a·n + grey, s 0.25, tol 1e-3, cap 30,000 and snapshots are D1's. Resumable.
Writes outputs/phase7l/runs/D2/<stem>.npz (x, c) and <stem>.json.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402
from training import matinputs as MI  # noqa: E402
from training import pd_mat as PM  # noqa: E402
from training import strips as ST  # noqa: E402
import phase7g_runs as G7  # noqa: E402

RULE, D, MODE, LAM_C, LAM_G = "Vb", 32, "clip", 3.0, 1.0
OUT = CM.OUT / "phase7l" / "runs" / "D2"
LINK = CM.EDGE / "outputs" / "phase7l" / "linking"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stems", default=None)
    a = ap.parse_args()
    torch.manual_seed(0)
    stems = CM.stems("train") + CM.stems("val") if a.stems is None else a.stems.split(",")
    env = CM.env_record("torch")
    (OUT / "snaps").mkdir(parents=True, exist_ok=True)
    for k, stem in enumerate(stems):
        CM.assert_allowed(stem)
        if (OUT / f"{stem}.json").exists():
            continue
        b = MI.read(RULE, stem)
        s2_ref = CM.read_bundle("working_default_regions_v1", stem)["region"]["s2"]
        if not np.array_equal(b["s2"], s2_ref):
            raise SystemExit(f"{stem}: the Vb bundle's S2 map differs from regions v1 (working_default_regions_v1)")
        z = np.load(LINK / f"{stem}.npz")
        rg = z["region_group"].astype(np.int64)
        s2 = b["s2"].astype(np.int64)
        if s2.max() >= len(rg):
            raise SystemExit(f"{stem}: region_group shorter than the S2 ids")
        lI = CM.log_I(stem).transpose(2, 0, 1)
        inp = ST.inputs_from_bundle(b, G7.cutoffs(RULE, stem, b), MI.theta(stem, b["w"].shape))
        smp = ST.samples(inp, D, MODE, extrapolate=True)
        P = PM.MatProblem(lI, b["n"].transpose(2, 0, 1), b["w"], b["eligible"], s2, smp, LAM_C, LAM_G, anchor="group", group_of=rg)
        snaps = []

        def snap(it, x64, c64, stem=stem, snaps=snaps):
            np.savez_compressed(OUT / "snaps" / f"{stem}_it{it}.npz", x=x64.float().cpu().numpy())
            snaps.append(it)
        t0 = time.time()
        r = PM.solve(P, s=0.25, tol=1e-3, cap=30000, snap=snap)
        if r["it"] not in snaps:
            np.savez_compressed(OUT / "snaps" / f"{stem}_stop.npz", x=r["x"].float().cpu().numpy())
        np.savez_compressed(OUT / f"{stem}.npz", x=r["x"].float().cpu().numpy(), c=r["c"].float().cpu().numpy(),
                            block_region=P.block_region, group_index=P.ureg)
        kd = smp["kind"]
        used = smp["omega"] > 0
        gsize = np.bincount(P.breg.cpu().numpy(), minlength=P.R)
        multi = gsize[P.breg.cpu().numpy()] > 1
        bc = P.bcnt.cpu().numpy()
        rec = dict(stem=stem, rule=RULE, D=D, mode=MODE, lam_c=LAM_C, lam_g=LAM_G, it=r["it"], converged=r["converged"], gap_rel=r["gap"]["rel"],
                   parts=r["parts"], seconds=r["seconds"], compile_seconds=r["compile_seconds"], wall=time.time() - t0, snapshots=snaps,
                   samples=dict(total=int(len(kd)), used=int(used.sum()), strip=int(((kd == "strip") & used).sum()),
                                fallback=int(((kd == "fallback") & used).sum()), dropped=int((kd == "dropped").sum())),
                   regions=dict(with_core=int(P.K), groups=int(P.R), in_multi_region_groups=int(multi.sum()),
                                core_px=int(bc.sum()), core_px_in_multi=int(bc[multi].sum()),
                                eligible_px_label0=int((b["eligible"] & (s2 == 0)).sum())),
                   hist=r["hist"], linking_npz_sha256=CM.sha256(LINK / f"{stem}.npz"), content_hash=b["content_hash"], config_hash=b["config_hash"], env=env)
        (OUT / f"{stem}.json").write_text(json.dumps(rec, indent=1, default=float))
        print(k + 1, len(stems), stem, "it", r["it"], "conv" if r["converged"] else "    ", "gap %.2e" % r["gap"]["rel"],
              "P %.5f A %.5f" % (r["parts"]["total"], r["parts"]["A"]), "regions", rec["regions"], "%.0fs" % rec["wall"], flush=True)
        del P
        torch.cuda.empty_cache()
    print("done", flush=True)


if __name__ == "__main__":
    main()
