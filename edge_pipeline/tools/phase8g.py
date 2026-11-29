#!/usr/bin/env python3
"""Phase 8g (parallel; CPU only; train + val only). Definitions: METRICS.md "Phase 8g (parallel)". Outputs under
outputs/phase8g/.

    edge_pipeline/run_cpu.sh tools/phase8g.py bundles0 [--workers 20]   # Part 0: illum_only_b_v1 bundles, gate, READY
    edge_pipeline/run_cpu.sh tools/phase8g.py report0  [--workers 24]   # Part 0: shares (labelled)
    edge_pipeline/run_cpu.sh tools/phase8g.py cleanup  [--dry-run]       # Part H
    edge_pipeline/run_cpu.sh tools/phase8g.py collect  [--workers 24]   # per-image records for Parts 1-4
    edge_pipeline/run_cpu.sh tools/phase8g.py part1 | part2 | part3 | part4
"""

import argparse
import shutil
import subprocess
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


def _r0_one(job):
    import cv2
    cv2.setNumThreads(1)
    import phase6_ab as P6
    from edge_pipeline import bundle as BU
    from edge_pipeline import labels as LB
    setname, stem, pairs = job
    ang = LB.angle_classes(setname, stem, pairs)
    cls = {p["t"]: ang[p["t"]][1] for p in pairs if p["type"] == "m"}
    b0 = BU.read(V1B / BASE, stem)
    b1 = BU.read(OUT / "bundles" / B0, stem)
    a0, a1 = HA.illum_node_set(b0), HA.illum_node_set(b1)
    out = dict(set=setname, stem=stem, n_nodes_base=int(a0.sum()), n_nodes_b=int(a1.sum()), arms={})
    for nm, b in (("base", b0), ("b", b1)):
        out["arms"][nm] = dict(merged=P6.decorate(HA.combined_cells(b.w, pairs), cls),
                               contour=P6.decorate(HA.combined_cells(b.w, pairs, long_rule=HA.contour_long_on(b.w < 0.5, a0)), cls))
    return out


def forms0():
    import phase6_ab as P6
    f = P6.forms()
    f |= {"b_relaxed_pf": (("b",), "wrel"), "b_relaxed_cont": (("b",), "relax"), "i_recall_pf": (("i",), "wrel"), "i_recall_cont": (("i",), "relax")}
    return f


def cmd_report0(a):
    T = labels()
    res = pool(_r0_one, [(s, st, T[(s, st)]) for s, st in SRC.jobs_42() + SRC.jobs_38()], a.workers)
    forms = forms0()
    S = dict(per_set={})
    for k, R in sets_of(res).items():
        idx = HA.boot_index(len(R))
        E = dict(nodes=dict(base=int(sum(r["n_nodes_base"] for r in R)), b=int(sum(r["n_nodes_b"] for r in R))))
        for rule in ("merged", "contour"):
            Pb = HA.per_image([r["arms"]["base"][rule] for r in R], forms)
            Pn = HA.per_image([r["arms"]["b"][rule] for r in R], forms)
            E[rule] = dict(base=HA.rate_table(Pb, idx), b=HA.rate_table(Pn, idx), delta=HA.delta_table(Pn, Pb, idx))
        S["per_set"][k] = E
    txt = json.dumps(S, indent=1, default=float)
    (OUT / "report0.json").write_text(txt)
    rows = (("b_relaxed_pf", "b pairs relaxed (pass/fail)"), ("b_relaxed_cont", "b pairs relaxed (continuous)"),
            ("conf_long_pf", "confusion on m (pass/fail)"), ("conf_long_cont", "confusion on m (continuous)"),
            ("conf_long_pf_within_lightness", "confusion on lightness-like m (pass/fail)"), ("conf_long_pf_within_chromatic", "confusion on chromatic m (pass/fail)"),
            ("i_recall_pf", "shadow recall (pass/fail)"), ("i_recall_cont", "shadow recall (continuous)"), ("recall_pf", "recall i + b (pass/fail)"))
    L = ["# Phase 8g Part 0: coinciding (b) edges relax (illum_only_b_v1 vs illum_only_regions_v1)", "", f"report0.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`.", ""]
    for k, E in S["per_set"].items():
        L += [f"## The {k}", "", f"Relaxing node pixels: base {E['nodes']['base']}, with b {E['nodes']['b']}.", ""]
        for rule in ("merged", "contour"):
            L += [f"### {rule} rule", "", "| quantity | base (w / unw) | with b (w / unw) | Δ weighted [CI] | Δ unweighted [CI] |", "|---|---|---|---|---|"]
            for key, lab in rows:
                b0, b1, d = E[rule]["base"][key], E[rule]["b"][key], E[rule]["delta"][key]
                L.append(f"| {lab} | {b0['w']['value']:.3f} / {b0['u']['value']:.3f} | {b1['w']['value']:.3f} / {b1['u']['value']:.3f} | "
                         f"{d['w']['value']:+.4f} [{d['w']['ci95'][0]:+.4f}, {d['w']['ci95'][1]:+.4f}] | {d['u']['value']:+.4f} [{d['u']['ci95'][0]:+.4f}, {d['u']['ci95'][1]:+.4f}] |")
            L.append("")
    (OUT / "report0.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------- Part H
P8 = SRC.OUT
DELETE = ([P8 / "phase8d_rev" / "bundles", P8 / "phase8d_rev" / "s1_tg0.05", P8 / "phase8d_rev" / "s1_tg0.1", P8 / "phase8b" / "s1",
           P8 / "phase8e" / "bundles" / "A", P8 / "phase8a" / "bundles"]
          + [P8 / "phase8b" / "bundles" / f"{arm}_regions_v3_b{b}" for arm in ("illum_only", "working_default", "working_default_nolap")
             for b in ("0.5", "1", "2", "8")])
MANIFESTS = {"phase8d_rev/bundles": (P8 / "phase8d_rev" / "bundles.json", "b354d8b6"), "phase8e/bundles/A": (P8 / "phase8e" / "bundles_A.json", "2585b1ca"),
             "phase8a/bundles": (P8 / "phase8a" / "bundles.json", "5a84978d"), "phase8b/bundles": (P8 / "phase8b" / "bundles.json", "1152a282"),
             "phase8b/s1": (P8 / "phase8b" / "s1a4.json", "6adc35bb")}
KEEP = [P8 / "phase8b" / "bundles" / f"{arm}_regions_v3_b4" for arm in ("illum_only", "working_default", "working_default_nolap")] + \
       [P8 / "phase8e" / "bundles" / "C", P8 / "phase8f" / "bundles", OUT / "bundles" / B0, P8 / "phase8d_rev" / "rho"]


def tree_manifest(d):
    lines = sorted(f"{p.relative_to(d)}:{file_sha256(p)}" for p in Path(d).rglob("*") if p.is_file())
    return hashlib.sha256("\n".join(lines).encode()).hexdigest(), len(lines)


def du(path):
    return int(subprocess.run(["du", "-sb", str(path)], capture_output=True, text=True, check=True).stdout.split()[0])


def cmd_cleanup(a):
    dec = (SRC.CODEBASE / "illumination_edge" / "DECISIONS.md").read_text()
    for d in DELETE + KEEP:
        if d.is_symlink() or any(par.is_symlink() for par in d.parents if SRC.ROOT in par.parents or par == SRC.ROOT):
            raise SystemExit(f"{d}: under a symlink (main checkout): refused")
    for name, (mf, pre) in MANIFESTS.items():
        sha = file_sha256(mf)
        if not sha.startswith(pre) or sha not in dec:
            raise SystemExit(f"{name}: manifest {mf.name} SHA-256 {sha[:8]} not recorded in DECISIONS.md")
    missing = [str(d) for d in DELETE if not d.exists()]
    rec = dict(delete=[], keep={}, missing=missing)
    tot = 0
    for d in DELETE:
        if not d.exists():
            continue
        n = du(d)
        tot += n
        e = dict(path=str(d.relative_to(SRC.ROOT)), bytes=n)
        if "s1" in d.name:
            e["tree_sha256"], e["n_files"] = tree_manifest(d)
        rec["delete"].append(e)
    for d in KEEP:
        if not d.exists():
            raise SystemExit(f"{d}: a set to keep is missing")
        rec["keep"][str(d.relative_to(SRC.ROOT))] = du(d)
    rec["bytes_to_free"] = tot
    rec["outputs_bytes_before"] = sum(du(P8 / x) for x in ("phase8a", "phase8b", "phase8d_rev", "phase8e", "phase8f", "phase8g"))
    if a.dry_run:
        print(json.dumps(rec, indent=1))
        return
    for d in DELETE:
        if d.exists():
            shutil.rmtree(d)
    rec["outputs_bytes_after"] = sum(du(P8 / x) for x in ("phase8a", "phase8b", "phase8d_rev", "phase8e", "phase8f", "phase8g"))
    rec["freed_bytes"] = rec["outputs_bytes_before"] - rec["outputs_bytes_after"]
    (OUT / "cleanup.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: v for k, v in rec.items() if k != "delete"} | dict(n_deleted=len(rec["delete"])), indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("bundles0")
    p.add_argument("--workers", type=int, default=20)
    for n in ("report0", "collect"):
        p = sub.add_parser(n)
        p.add_argument("--workers", type=int, default=24)
    p = sub.add_parser("cleanup")
    p.add_argument("--dry-run", action="store_true")
    for n in ("part1", "part2", "part3", "part4"):
        sub.add_parser(n)
    a = ap.parse_args()
    dict(bundles0=cmd_bundles0, report0=cmd_report0, cleanup=cmd_cleanup)[a.cmd](a)


if __name__ == "__main__":
    main()
