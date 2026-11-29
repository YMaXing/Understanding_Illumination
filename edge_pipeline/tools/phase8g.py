#!/usr/bin/env python3
"""Phase 8g (parallel; CPU only; train + val only). Definitions: METRICS.md "Phase 8g (parallel)". Outputs under
outputs/phase8g/.

    edge_pipeline/run_cpu.sh tools/phase8g.py bundles0 [--workers 20]   # Part 0: illum_only_b_v1 bundles, gate, READY
    edge_pipeline/run_cpu.sh tools/phase8g.py report0  [--workers 24]   # Part 0: shares (labelled)
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase8b_regions import labels, pool, sets_of  # noqa: E402
from edge_pipeline import harness as HA  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import file_sha256  # noqa: E402

OUT = SRC.OUT / "phase8g"
V1B = SRC.OUT / "bundles"
BASE = "illum_only_regions_v1"
B0 = "illum_only_b_v1"
CFG_DIR = SRC.ROOT / "configs" / "phase8g"
CS = SRC.OUT / "phase8f" / "cscores"
CREATED = "2026-11-28T00:00:00"


# ---------------------------------------------------------------- Part 0
def make_config0():
    from edge_pipeline import config as CF
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    src = (SRC.ROOT / "configs" / f"{BASE}.yaml").read_text().splitlines()
    k = 0
    while k < len(src) and src[k].startswith("#"):
        k += 1
    sha = file_sha256(CS / "thresholds.json")
    out = [f"# {B0}: {BASE} plus coinciding (b) edges (Phase 8g Part 0, parallel): suppressed step nodes on shadow-like",
           "# contours (score < 0.5) are exempt from the subtraction and relax; their material evidence and regions v1 are unchanged. Not adopted."]
    for ln in src[k:]:
        if ln.strip().startswith("name:") and not ln.startswith(" "):
            ln = f"name: {B0}"
        if ln.startswith("# reserved slots"):
            out += ["  - name: coinciding_b          # Phase 8g Part 0: shadow-like contours among suppressed step nodes",
                    "    enabled: true", "    params:", "      p_max: 0.5", "      r_sub: 2.0", f"      cache_sha256: \"{sha}\"", ""]
        out.append(ln)
        if ln.strip().startswith("r_sub:") and ln.startswith("  r_sub"):
            out.append("  lift_subtraction: coinciding_b         # Phase 8g: nodes coinciding_b examined relax (subtraction lifted)")
    (CFG_DIR / f"{B0}.yaml").write_text("\n".join(out) + "\n")
    cfg = CF.load(CFG_DIR / f"{B0}.yaml")
    assert cfg.policy.lift_subtraction == "coinciding_b" and [e.name for e in cfg.pass1][-1] == "coinciding_b"
    return CF.config_hash(cfg)


def _b0_one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import bundle_reader as BR
    from edge_pipeline import config as CF
    from edge_pipeline import pipeline as PL
    from edge_pipeline import policy as PO
    from edge_pipeline import writer as WR
    from edge_pipeline.hashing import array_sha256
    from edge_pipeline.provenance import LOCK
    setname, stem, out_dir = job
    cfg = CF.load(CFG_DIR / f"{B0}.yaml")
    run = PL.run(cfg, setname, stem)
    b = WR.bundle_from_run(run, cfg, created=CREATED)
    g = run.graph
    sup0 = PO.suppressed(g, cfg.policy.r_sub)
    lift = PO.lifted(g, "coinciding_b")
    info = dict(stem=stem, set=setname, content_hash=b.content_hash(), w_sha256=array_sha256(b.w), region_hash=b.region["meta"]["content_hash"],
                n_suppressed=int(sup0.sum()), n_b=int((sup0 & lift).sum()), n_lift_outside_sup=int((lift & ~sup0).sum()))
    if out_dir is None:                                   # determinism pass: recompute only
        return info
    b.write(out_dir)
    lock = file_sha256(LOCK)
    r = BR.read_bundle(out_dir, stem, expect_env_hash=lock)
    with np.load(Path(out_dir) / f"{stem}.npz") as z:
        na = {k: z[k] for k in z.files}
    with np.load(V1B / BASE / f"{stem}.npz") as z:
        oa = {k: z[k] for k in z.files}
    same = lambda keys: all(k in na and na[k].dtype == oa[k].dtype and na[k].shape == oa[k].shape and na[k].tobytes() == oa[k].tobytes() for k in keys)
    keys = sorted(k for k in oa if k.startswith("region/")) + ["group_ids", "isd", "w_geom_term", "graph/p_mat", "graph/p_illum"]
    info |= dict(reader_ok=r["content_hash"] == b.content_hash(), env_hash_is_lock=b.provenance["env"]["env_hash"] == lock,
                 groups_in_reader=bool(np.array_equal(r["region"]["s2"], r["group_ids"])), base_arrays_identical=bool(same(keys)),
                 w_le_base=bool((na["w"] <= oa["w"]).all()), w_changed=bool(not np.array_equal(na["w"], oa["w"])))
    return info


def cmd_bundles0(a):
    ch = make_config0()
    d = OUT / "bundles" / B0
    if (d / "READY").exists():
        raise SystemExit(f"{d}/READY exists: refusing to overwrite a released bundle set")
    jobs = SRC.jobs_42() + SRC.jobs_38()
    r1 = pool(_b0_one, [(s, t, str(d)) for s, t in jobs], a.workers)
    r2 = {r["stem"]: r for r in pool(_b0_one, [(s, t, None) for s, t in jobs], a.workers)}
    keys = ("reader_ok", "env_hash_is_lock", "groups_in_reader", "base_arrays_identical", "w_le_base")
    for r in r1:
        r["recomputed_equal"] = all(r[k] == r2[r["stem"]][k] for k in ("content_hash", "w_sha256", "region_hash"))
    S = dict(n=len(r1), config=B0, config_hash=ch, cache_thresholds_sha256=file_sha256(CS / "thresholds.json"),
             **{k: int(sum(r[k] for r in r1)) for k in keys + ("recomputed_equal", "w_changed")},
             no_lift_outside_suppressed=int(sum(r["n_lift_outside_sup"] == 0 for r in r1)),
             sha256_sorted_content_hashes=hashlib.sha256("\n".join(sorted(f"{r['stem']}:{r['content_hash']}" for r in r1)).encode()).hexdigest())
    S["pass"] = all(S[k] == len(jobs) for k in keys + ("recomputed_equal", "no_lift_outside_suppressed"))
    for k, R in sets_of(r1).items():
        S[f"share_b_{k}"] = dict(n_suppressed=int(sum(r["n_suppressed"] for r in R)), n_b=int(sum(r["n_b"] for r in R)))
        S[f"share_b_{k}"]["share"] = S[f"share_b_{k}"]["n_b"] / max(S[f"share_b_{k}"]["n_suppressed"], 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "bundles0.json").write_text(json.dumps(dict(summary=S, run1=r1), indent=1))
    if S["pass"]:
        (d / "READY").write_bytes(b"")
    print(json.dumps(S, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("bundles0")
    p.add_argument("--workers", type=int, default=20)
    a = ap.parse_args()
    dict(bundles0=cmd_bundles0)[a.cmd](a)


if __name__ == "__main__":
    main()
