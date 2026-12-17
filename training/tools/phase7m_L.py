#!/usr/bin/env python3
"""Phase 7m Part L (METRICS.md "Phase 7m, consolidated"): the built levers at the optimum level. Reads no labels.

    taskset -c 0-3 training/run.sh tools/phase7m_L.py check --config N            # bundle set check only
    taskset -c 0-3 training/run.sh tools/phase7m_L.py solve --config N            # all 80, Part C solver settings
    taskset -c 0-3 training/run.sh tools/phase7m_L.py solve --combo R E Q         # the combination (R, E: config numbers or 0)

The base loss (a·n + grey, λ_m 1, q 0.95 unless configuration 9, δ 1e-4, η 1e-6) on each configuration's bundle arrays;
pd_fast with s 0.25, tolerance 1e-3, cap 40,000, as tools/phase7l_runs.py. Configuration 1 is Phase 7l Part C's run
(not re-solved). Prep bundles are read in place, read-only. Resumable. Writes outputs/phase7m/L/runs/<name>/.
"""

import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PJ  # noqa: E402  (data roots: project_paths.py; PP is pd_param here)
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training import common as CM  # noqa: E402

PREP = PJ.legacy("codebase-prep-8a") / "edge_pipeline" / "outputs"
OUT = CM.OUT / "phase7m" / "L"
RUN_C = CM.OUT / "phase7l" / "runs" / "C_an_bg__illum_only__lam1"
BASE = CM.BUNDLES / "illum_only_regions_v1"
LAM, DELTA, ETA, S, CAP = 1.0, 1e-4, 1e-6, 0.25, 40000
# number: (name, family, bundle dir, recorded SHA-256 over sorted "stem:content_hash" lines (None: not checked), q)
CONFIGS = {
    1: ("base", "base", BASE, None, 0.95),
    2: ("hard_score_keep_split_5", "region", PREP / "phase8e" / "bundles" / "C" / "illum_only_regions_v4_C_gbt_fpr0.05",
        "f63d276851bb7b1c98af4406fae6acac84bfd8d5a2e80f2a0a2414b6992a8a1d", 0.95),
    3: ("soft_score_merger_b4_g0.5", "region", PREP / "phase8f" / "bundles" / "C" / "illum_only_regions_v3_soft_b4_g0.5",
        "8661086bdc450b4ca58bcf2c1387ef55fd346fc096a4d6055ad365078b1435a7", 0.95),
    4: ("cost_merger_v3_b4", "region", PREP / "phase8b" / "bundles" / "illum_only_regions_v3_b4",
        "77791eac767b28f0491715a667f6b16cc69e01a8bf61f6bd1e457bf4cdcd9595", 0.95),
    5: ("combined_edges_8j", "edge", PREP / "phase8j" / "bundles17" / "illum_only_regions_v1_band2-4_combined",
        "a44004c0f81485f24de1aa0d7365e0c8a24b12f5fe0f9f405d6fac170628e57b", 0.95),
    6: ("coinciding_edges_8g", "edge", PREP / "phase8g" / "bundles" / "illum_only_b_v1",
        "54a2e251ebbe82dc0696a5494df98a7a1ac94a1b705ee09f2ed60435939246d3", 0.95),
    7: ("narrow_band_8i", "edge", PREP / "phase8i" / "bundles" / "illum_only_regions_v1_band2-4",
        "6b0c4aa869b82f3b206a279cf26b6fb435043b830384f8af2cc84390834e6920", 0.95),
    8: ("depth_keep_split_d1", "region", CM.EDGE / "outputs" / "phase7m" / "bundles" / "illum_only_regions_v4_A_d1",
        "MANIFEST_A", 0.95),
    9: ("base_q0.90", "q", BASE, None, 0.90),
}
MANIFEST_A = PREP / "phase8e" / "bundles_A.json"


def recorded(num):
    h = CONFIGS[num][3]
    if h == "MANIFEST_A":
        return json.loads(MANIFEST_A.read_text())["summary"]["illum_only_regions_v4_A_d1"]["sha256_sorted_content_hashes"]
    return h


def read(path, stem):
    CM.assert_allowed(stem)
    b = CM.bundle_reader().read_bundle(Path(path), stem, expect_env_hash=CM.sha256(CM.EDGE_ENV_LOCK))
    if b["isd"] is None or b["region"] is None:
        raise ValueError(f"{path}/{stem}: a schema-0.4 region bundle is required")
    r = b["region"]
    masks = {k: r[f"mask/{k}"].astype(bool) for k in ("band", "sky", "saturated", "small")}
    return dict(w=b["w"], n=b["isd"], regions=b["group_ids"].astype(np.int64), masks=masks, content_hash=b["content_hash"],
                config_hash=b["meta"]["provenance"]["config_hash"])


def eligible(masks):
    return ~(masks["band"] | masks["sky"] | masks["saturated"] | masks["small"])


def set_digest(path, stems):
    return hashlib.sha256("\n".join(sorted(f"{s}:{read(path, s)['content_hash']}" for s in stems)).encode()).hexdigest()


def spec(a):
    """(name, region bundle, edge bundle, q) for --config or --combo."""
    if a.config is not None:
        nm, fam, path, _, q = CONFIGS[a.config]
        return nm, path, path, q
    r, e, q = a.combo
    rp = CONFIGS[r][2] if r else BASE
    ep = CONFIGS[e][2] if e else BASE
    qq = 0.90 if q else 0.95
    return f"combo_r{r}_e{e}_q{qq:.2f}", rp, ep, qq


def loss_inputs(rp, ep, stem):
    """Region ids and region masks from rp, w and isd from ep (the registered combination; rp == ep for a single one)."""
    R = read(rp, stem)
    E = R if Path(ep) == Path(rp) else read(ep, stem)
    return dict(w=E["w"], n=E["n"], regions=R["regions"], eligible=eligible(R["masks"]),
                hashes=dict(region=R["content_hash"], edge=E["content_hash"], region_config=R["config_hash"], edge_config=E["config_hash"]))


def cmd_check(a):
    stems = CM.stems("train") + CM.stems("val")
    nums = [a.config] if a.config else ([a.combo[0], a.combo[1]] if a.combo else [])
    out = {}
    for n in [x for x in nums if x]:
        path, rec = CONFIGS[n][2], recorded(n)
        if rec is None:
            out[n] = dict(path=str(path), digest=None, recorded=None, ok=True)
            continue
        dg = set_digest(path, stems)
        out[n] = dict(path=str(path), digest=dg, recorded=rec, ok=dg == rec)
        if dg != rec:
            raise SystemExit(f"configuration {n}: bundle set digest {dg} differs from the recorded {rec}")
    print(json.dumps(out, indent=1), flush=True)
    return out


def cmd_solve(a):
    import torch
    from training import pd_fast as PF
    from training import pd_param as PP
    from training import pd_solver as PD
    if a.config == 1:
        raise SystemExit("configuration 1 is Phase 7l Part C's run; not re-solved")
    chk = cmd_check(a)
    nm, rp, ep, q = spec(a)
    d = OUT / "runs" / nm
    d.mkdir(parents=True, exist_ok=True)
    (d / "check.json").write_text(json.dumps(dict(check={str(k): v for k, v in chk.items()}, region=str(rp), edge=str(ep), q=q), indent=1))
    torch.manual_seed(0)
    env = CM.env_record("torch")
    ss = CM.stems("train") + CM.stems("val")
    for k, stem in enumerate(ss):
        if (d / f"{stem}.json").exists():
            continue
        li = loss_inputs(rp, ep, stem)
        lI = CM.log_I(stem).transpose(2, 0, 1)
        n = li["n"].transpose(2, 0, 1)
        args = (lI, n, li["w"], li["regions"], li["eligible"], q, LAM, DELTA, ETA)
        Pf = PP.ParamProblem(*args, kind="an_bg", device="cuda", dtype=torch.float32)
        Pg = Pp = PP.ParamProblem(*args, kind="an_bg", device="cuda")
        t0 = time.time()
        r = PF.solve("an_bg", Pf, Pg, Pp, li["regions"], s=S, tol=PD.TOL, cap=CAP, alt_every=None, snap=None)
        ob = Pg.objective(r["x"], r["ct"])
        rec = dict(stem=stem, config=nm, region_bundle=str(rp), edge_bundle=str(ep), model="an_bg", lam=LAM, q=q, s=S, delta=DELTA,
                   eta=ETA, cap=CAP, it=r["it"], converged=r["converged"], gap_rel=r["gap"]["rel"], P_over_N=ob["total"],
                   S=ob["S"], M=ob["M"], Q=ob["Q"], E=ob["E"], seconds=r["seconds"], compile_seconds=r["compile_seconds"],
                   wall=time.time() - t0, **li["hashes"], env=env)
        np.savez_compressed(d / f"{stem}.npz", x=r["x"].float().cpu().numpy(), c=(r["ct"] * Pg.isq[:, None]).float().cpu().numpy())
        (d / f"{stem}.json").write_text(json.dumps(rec, indent=1, default=float))
        print(k + 1, len(ss), nm, stem, "it", r["it"], "conv" if r["converged"] else "    ", "gap %.2e" % r["gap"]["rel"],
              "P/N %.6f" % ob["total"], "%.0fs" % rec["wall"], flush=True)
        del Pf, Pg, Pp
        torch.cuda.empty_cache()
    (d / "DONE").write_text("done\n")
    print("done", nm, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["check", "solve"])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--config", type=int, choices=sorted(CONFIGS))
    g.add_argument("--combo", type=int, nargs=3, metavar=("REGION", "EDGE", "Q090"))
    a = ap.parse_args()
    dict(check=cmd_check, solve=cmd_solve)[a.cmd](a)


if __name__ == "__main__":
    main()
