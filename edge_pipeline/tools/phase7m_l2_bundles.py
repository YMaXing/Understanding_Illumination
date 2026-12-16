#!/usr/bin/env python3
"""Phase 7m Part L2, addenda 1 and 2 (training branch METRICS.md "Part L2, addendum 1 / 2"): bundles of configuration 3
plus one Phase 8j combined-bundle component (O occlusion evidence, G short-contour gating, R glossy release) or with the
deployable Phase 8j score in the soft merger (S); and the control (configuration 3 itself, rebuilt). CPU only.

Branch prep-7m-l2 from prep-8r 0f55e27 (owner rule 2026-12-01: new prep branches from prep-8r), in its own worktree
../codebase-prep-l2, wired as codebase-prep-8r is (the same input symlinks; edge_pipeline/outputs/ a real folder whose
children link to the shared prep outputs, read only; its own outputs/phase7m_l2/ real). No other worktree is checked out
or edited. The tool imports this worktree's committed edge_pipeline package (clean, checked first; the policy / pipeline /
regions / resolver / adapter files are identical to the recorded commit d66d4e5).

    taskset -c 0-3 edge_pipeline/run_cpu.sh tools/phase7m_l2_bundles.py precheck
    taskset -c 0-3 edge_pipeline/run_cpu.sh tools/phase7m_l2_bundles.py build [--workers 4]

build: run 1 into outputs/phase7m_l2/bundles/<name>/, run 2 (a second, independent pool) into
outputs/phase7m_l2/bundles_run2/<name>/, the gate against configuration 3's bundles
(outputs/phase8f/bundles/C/illum_only_regions_v3_soft_b4_g0.5), and outputs/phase7m_l2/bundles.json.
Build path: configuration 3's (phase8f._bundle_one: load the config, run the pipeline, write with created
2026-11-28T00:00:00). For S the region builder's score cache folder (regions_v5.CSCORES) is outputs/phase8j/cscores.
"""

import argparse
import hashlib
import json
import multiprocessing
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve()
MY_ROOT = HERE.parents[2]                                         # the checkout this runs in (built in the removed codebase-prep-l2 worktree)
BASE_COMMIT = "0f55e27"                                           # prep-8r
sys.path[:0] = [str(MY_ROOT / "edge_pipeline")]
import numpy as np  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import array_sha256, file_sha256  # noqa: E402

assert SRC.ROOT == MY_ROOT / "edge_pipeline", SRC.ROOT
CFG_DIR = MY_ROOT / "edge_pipeline" / "configs"
CREATED = "2026-11-28T00:00:00"                                  # tools/phase8f.py CREATED (configuration 3's build)
OUT = SRC.OUT / "phase7m_l2"
C3 = SRC.OUT / "phase8f" / "bundles" / "C" / "illum_only_regions_v3_soft_b4_g0.5"
C3_MANIFEST = SRC.OUT / "phase8f" / "bundles_C.json"
C3_DIGEST = "8661086bdc450b4ca58bcf2c1387ef55fd346fc096a4d6055ad365078b1435a7"   # training METRICS.md Part L, configuration 3
CS8J = SRC.OUT / "phase8j" / "cscores"
SCORE8J = SRC.OUT / "phase8j" / "score" / "bplus" / "model_8e+seg_gbt.json"
CONFIGS = {   # name: (config file, allowed-to-differ rule)
    "control": (CFG_DIR / "phase8f" / "C" / "illum_only_regions_v3_soft_b4_g0.5.yaml", "none"),
    "l2_O_occlusion": (CFG_DIR / "phase7m_l2" / "l2_O_occlusion.yaml", "w_and_regions"),
    "l2_G_minlen16": (CFG_DIR / "phase7m_l2" / "l2_G_minlen16.yaml", "w_and_regions"),
    "l2_R_glossy": (CFG_DIR / "phase7m_l2" / "l2_R_glossy.yaml", "glossy"),
    "l2_S_score8j": (CFG_DIR / "phase7m_l2" / "l2_S_score8j.yaml", "regions"),
}
W_SET = {"w", "w_illum_term", "mask/unresolved"}


def git(*a, cwd=MY_ROOT):
    return subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


def precheck():
    head = git("rev-parse", "--short", "HEAD")
    dirty = git("status", "--porcelain")
    mine = head
    on_base = subprocess.run(["git", "merge-base", "--is-ancestor", BASE_COMMIT, "HEAD"], cwd=MY_ROOT).returncode == 0
    same = {}
    for f in ("policy.py", "aux_inputs.py", "pipeline.py", "regions.py", "regions_v4.py", "regions_v5.py", "writer.py", "config.py",
              "resolvers/h35sb_glossy.py", "resolvers/h35sb.py", "adapters.py"):
        p = f"edge_pipeline/edge_pipeline/{f}"
        same[f] = git("rev-parse", f"HEAD:{p}") == git("rev-parse", f"d66d4e5:{p}")
    tab = SRC.split_table()
    M = json.loads(SCORE8J.read_text())
    fold_splits = sorted({tab[s]["split"] for s in M["folds"]})
    th8j = json.loads((CS8J / "thresholds.json").read_text())
    R = dict(prep_head=head, on_prep_8r=on_base, prep_clean=not dirty, prep_dirty=dirty.splitlines()[:20], my_head=mine, base_commit=BASE_COMMIT,
             files_equal_to_d66d4e5=same, score8j=dict(model=str(SCORE8J), sha256=file_sha256(SCORE8J), n_fold_images=len(M["folds"]),
                                                     fold_splits=fold_splits, train_only=fold_splits == ["train"],
                                                     cache_thresholds_sha256=file_sha256(CS8J / "thresholds.json"),
                                                     cache_n=len(th8j["npz_sha256"])))
    R["ok"] = bool(on_base and R["prep_clean"] and all(same.values()) and R["score8j"]["train_only"])
    return R


def _one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import bundle_reader as BR
    from edge_pipeline import config as CF
    from edge_pipeline import pipeline as PL
    from edge_pipeline import regions_v5 as R5
    from edge_pipeline import writer as WR
    from edge_pipeline.provenance import LOCK
    name, setname, stem, out_dir, glossy = job
    R5.CSCORES = CS8J if name == "l2_S_score8j" else SRC.OUT / "phase8f" / "cscores"
    cfg = CF.load(CONFIGS[name][0])
    run = PL.run(cfg, setname, stem)
    b = WR.bundle_from_run(run, cfg, created=CREATED)
    b.write(out_dir)
    lock = file_sha256(LOCK)
    r = BR.read_bundle(out_dir, stem, expect_env_hash=lock)
    with np.load(Path(out_dir) / f"{stem}.npz") as z:
        na = {k: z[k] for k in z.files}
    with np.load(C3 / f"{stem}.npz") as z:
        oa = {k: z[k] for k in z.files}
    same = lambda k: k in na and k in oa and na[k].dtype == oa[k].dtype and na[k].shape == oa[k].shape and na[k].tobytes() == oa[k].tobytes()
    differ = sorted(k for k in set(na) | set(oa) if not same(k))
    rule = CONFIGS[name][1]
    region = lambda k: k.startswith("region/") or k == "group_ids"
    if rule == "none":
        allowed = lambda k: False
    elif rule == "regions":
        allowed = region
    elif rule == "w_and_regions":
        allowed = lambda k: region(k) or k in W_SET
    else:                  # glossy release: on a non-glossy image only graph/meta (the resolver's record) may change
        allowed = (lambda k: region(k) or k in W_SET or k.startswith("graph/") or k.startswith("delta/")) if glossy else (lambda k: k == "graph/meta")
    unexpected = [k for k in differ if not allowed(k)]
    reg = {k: na[k] for k in sorted(na) if region(k)}
    return dict(config=name, stem=stem, glossy=glossy, content_hash=b.content_hash(), w_sha256=array_sha256(na["w"]),
                region_sha256=hashlib.sha256(b"".join(array_sha256(v).encode() for v in reg.values())).hexdigest(),
                reader_ok=r["content_hash"] == b.content_hash(), env_hash_is_lock=b.provenance["env"]["env_hash"] == lock,
                only_expected_differ=not unexpected, differ=differ[:16], unexpected=unexpected[:16],
                w_changed="w" in differ, regions_changed=any(region(k) for k in differ), config_hash=b.provenance.get("config_hash"))


def build(workers):
    tab = SRC.split_table()
    jobs80 = SRC.jobs_42() + SRC.jobs_38()
    if len(jobs80) != 80:
        raise SystemExit(f"{len(jobs80)} jobs, not 80")
    c3_hash = {}
    for _, s in jobs80:
        c3_hash[s] = json.loads((C3 / f"{s}.json").read_text())["content_hash"]
    dg = hashlib.sha256("\n".join(sorted(f"{s}:{h}" for s, h in c3_hash.items())).encode()).hexdigest()
    if dg != C3_DIGEST:
        raise SystemExit(f"configuration 3's bundles differ from the recorded set ({dg})")
    runs = {}
    for tag, root in (("run1", OUT / "bundles"), ("run2", OUT / "bundles_run2")):
        jobs = [(n, st, s, str(root / n), bool(tab[s]["glossy_pool"])) for n in CONFIGS for st, s in jobs80]
        # a fresh pool per run (run 2 is independent of run 1); spawned, single-threaded workers as in phase8b_regions.pool
        # (forked workers deadlocked on a lock inherited from the threaded parent, 2026-12-03)
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[k] = "1"
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            runs[tag] = list(ex.map(_one, jobs))
        print(tag, "done", len(runs[tag]), flush=True)
    r2 = {(r["config"], r["stem"]): r for r in runs["run2"]}
    S = {}
    for n in CONFIGS:
        rows = [r for r in runs["run1"] if r["config"] == n]
        det = [r["content_hash"] == r2[(n, r["stem"])]["content_hash"] and r["w_sha256"] == r2[(n, r["stem"])]["w_sha256"]
               and r["region_sha256"] == r2[(n, r["stem"])]["region_sha256"] for r in rows]
        S[n] = dict(n=len(rows), reader_ok=sum(r["reader_ok"] for r in rows), env_hash_is_lock=sum(r["env_hash_is_lock"] for r in rows),
                    only_expected_differ=sum(r["only_expected_differ"] for r in rows), deterministic=sum(det),
                    w_changed=sum(r["w_changed"] for r in rows), regions_changed=sum(r["regions_changed"] for r in rows),
                    w_changed_glossy=sum(r["w_changed"] and r["glossy"] for r in rows), n_glossy=sum(r["glossy"] for r in rows),
                    arrays_differing=sorted({k for r in rows for k in r["differ"]}),
                    unexpected=sorted({k for r in rows for k in r["unexpected"]}),
                    sha256_sorted_content_hashes=hashlib.sha256("\n".join(sorted(f"{r['stem']}:{r['content_hash']}" for r in rows)).encode()).hexdigest())
        if n == "control":
            S[n]["equals_configuration_3"] = sum(r["content_hash"] == c3_hash[r["stem"]] for r in rows)
    keys = ("reader_ok", "env_hash_is_lock", "only_expected_differ", "deterministic")
    S["control_pass"] = S["control"]["equals_configuration_3"] == 80
    S["pass"] = {n: bool(S["control_pass"] and all(S[n][k] == 80 for k in keys)) for n in CONFIGS}
    (OUT / "bundles.json").write_text(json.dumps(dict(summary=S, run1=runs["run1"], run2=runs["run2"]), indent=1))
    print(json.dumps(S, indent=1), flush=True)
    print("bundles.json", file_sha256(OUT / "bundles.json"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("precheck", "build"))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    pc = precheck()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"precheck_{a.cmd}.json").write_text(json.dumps(pc, indent=1))
    print(json.dumps(pc, indent=1), flush=True)
    if not pc["ok"]:
        raise SystemExit("precheck failed: nothing is built")
    if a.cmd == "build":
        build(a.workers)


if __name__ == "__main__":
    main()
