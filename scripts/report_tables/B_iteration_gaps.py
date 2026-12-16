#!/usr/bin/env python3
"""Report tables, owner ruling 5b (iteration part): relative duality gap at 20,000 and 40,000 iterations against the
registered bar G = 0.0374725623221707, for configuration 3 (train 60, val 20) and for amir_adnan_096 under the
first-derivative soft step + confidence solve.

Read-only; no solve. Inputs:
  - training/outputs/phase7m/M/iters_cfg3.json (Part M iteration study; SHA-256 recorded in DECISIONS @ d05f4ac, Part M
    entry 2026-12-01): per-cap median / p90 of gap_rel over the 80 and n_converged. Hash-verified.
  - training/outputs/phase7m/M/iters_cfg3/meta/<stem>.json (per-image gap_rel at each snapshot of the same 60k-cap solve;
    cap_20000 = the snapshot20k the train comparisons use). NOT hash-recorded; used only after reproducing
    iters_cfg3.json's per-cap median, p90 and n_converged exactly (self-check).
  - training/outputs/phase7m/M/batch_cfg3/<stem>/<stem>_optimum.json (val 20k solves, cfg3.batch20k). NOT hash-recorded;
    checked against report-assets continuation.json (committed @ 4b68b92, bd56149: gap20_stored, gap40 for 6 images)
    and the committed follow-up entry (median 0.0180, max 0.1905, 6 above G over the 20).
  - pipeline_study/runs/d_soft_conf.g_none.r_frozen{,.cap40k}/amir_adnan_096/amir_adnan_096_optimum.json, checked against
    DECISIONS @ d05f4ac (0.0834 at 20k -> 0.0525 at 40k).
  - scope image lists from eval/stage1_rerank60/results.json and eval/stage6/results.json (hashes recorded).
Output: report/derived/iterations/B_iteration_gaps.{json,md} in the codebase-report worktree.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

PROJECT = PP.root("project")
M = PP.legacy("codebase") / "training" / "outputs" / "phase7m" / "M"
EV = PP.root("pipeline_study") / "eval"
RUNS = PP.root("pipeline_study") / "runs"
OUTD = PP.REPO / "report" / "derived" / "iterations"
G = 0.0374725623221707
REC = {M / "iters_cfg3.json": "c68e6839d65da54704b346a4bfa75216d9c1ed67f291a97b0c3f3a9e777dd4f2",
       EV / "stage1_rerank60" / "results.json": "64087bd3e99c3f5aa01f",
       EV / "stage6" / "results.json": "0cbee1117ae97fe52dc5"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    fails = []
    for p, pre in REC.items():
        h = sha(p)
        print(f"input {p} sha256 {h} recorded {pre} {'MATCH' if h.startswith(pre) else 'DIFFERS'}")
        if not h.startswith(pre):
            fails.append(str(p))
    cont = json.loads(subprocess.run(["git", "-C", str(PP.legacy("codebase")), "show",
                                      "4b68b92:illumination_edge/report_assets/continuation/continuation.json"],
                                     capture_output=True, check=True).stdout)
    print("input git 4b68b92:illumination_edge/report_assets/continuation/continuation.json (committed)")
    it = json.loads((M / "iters_cfg3.json").read_text())
    train = sorted(json.loads((EV / "stage1_rerank60" / "results.json").read_text())["scopes"]["train"]["images"])
    val = sorted(json.loads((EV / "stage6" / "results.json").read_text())["scopes"]["val"]["images"])
    meta = {}
    hl = []
    for f in sorted((M / "iters_cfg3" / "meta").glob("*.json")):
        meta[f.stem] = json.loads(f.read_text())
        hl.append(f"{f.stem} {sha(f)}")
    print(f"input iters_cfg3/meta: {len(meta)} files, combined SHA-256 over sorted 'stem sha' lines "
          f"{hashlib.sha256(chr(10).join(hl).encode()).hexdigest()}")
    assert sorted(meta) == sorted(train + val)
    # self-check against the hash-verified summary
    for cap in it["caps"]:
        g = np.array([meta[s]["caps"][str(cap)]["gap_rel"] for s in sorted(meta)])
        conv = sum(bool(meta[s]["caps"][str(cap)]["converged"]) for s in meta)
        st = it["by_cap"][str(cap)]
        ok = (float(np.median(g)) == st["duality_gap_rel"]["median"] and float(np.percentile(g, 90)) == st["duality_gap_rel"]["p90"]
              and conv == st["n_converged"])
        print(f"check cap {cap}: median {np.median(g)} p90 {np.percentile(g, 90)} converged {conv} vs stored "
              f"{st['duality_gap_rel']['median']} {st['duality_gap_rel']['p90']} {st['n_converged']} -> {'OK' if ok else 'MISMATCH'}")
        if not ok:
            fails.append(f"cap {cap}")
    # val batch20k
    bat = {s: json.loads((M / "batch_cfg3" / s / f"{s}_optimum.json").read_text()) for s in val}
    gb = {s: bat[s]["gap_rel"] for s in val}
    for r in cont["prep"]:
        if gb[r["stem"]] != r["gap20_stored"]:
            fails.append(f"batch gap {r['stem']}")
    above = sorted(s for s in val if gb[s] > G)
    med = float(np.median(list(gb.values())))
    print(f"check batch_cfg3 val: above G {len(above)} (committed 6), median {med:.4f} (committed 0.0180), max "
          f"{max(gb.values()):.4f} (committed 0.1905), gap20_stored of the 6 equal -> {'OK' if not [f for f in fails if 'batch' in f] else 'MISMATCH'}")
    if len(above) != 6 or f"{med:.4f}" != "0.0180" or f"{max(gb.values()):.4f}" != "0.1905" or set(above) != {r["stem"] for r in cont["prep"]}:
        fails.append("batch summary")
    # 096 first derivative
    d20 = json.loads((RUNS / "d_soft_conf.g_none.r_frozen" / "amir_adnan_096" / "amir_adnan_096_optimum.json").read_text())
    d40 = json.loads((RUNS / "d_soft_conf.g_none.r_frozen.cap40k" / "amir_adnan_096" / "amir_adnan_096_optimum.json").read_text())
    print(f"check amir_adnan_096 d: 20k gap {d20['gap_rel']:.4f} (DECISIONS 0.0834), 40k gap {d40['gap_rel']:.4f} (0.0525), "
          f"its {d20['it']} / {d40['it']}")
    if f"{d20['gap_rel']:.4f}" != "0.0834" or f"{d40['gap_rel']:.4f}" != "0.0525":
        fails.append("096")
    if fails:
        print("SELF-CHECK FAILED", fails)
        sys.exit(1)
    print("SELF-CHECK PASSED")

    def summ(stems, cap):
        g = {s: meta[s]["caps"][str(cap)]["gap_rel"] for s in stems}
        a = sorted((s for s in stems if g[s] > G), key=lambda s: -g[s])
        return dict(n=len(stems), median=float(np.median(list(g.values()))), max=max(g.values()),
                    argmax=max(g, key=g.get), n_above_G=len(a), above_G={s: g[s] for s in a})
    out = dict(G=G, script=Path(__file__).name,
               cfg3_snapshot_solve={"train": {c: summ(train, c) for c in (20000, 40000)}, "val": {c: summ(val, c) for c in (20000, 40000)}},
               cfg3_batch20k_val=dict(gaps=gb, above_G=above, median=med),
               cfg3_val_cap40k_continuation={r["stem"]: dict(gap20=r["gap20_stored"], gap40=r["gap40"]) for r in cont["prep"]},
               amir_adnan_096_d_first=dict(gap20=d20["gap_rel"], gap40=d40["gap_rel"], it20=d20["it"], it40=d40["it"]),
               amir_adnan_096_cfg3_snapshot={c: meta["amir_adnan_096"]["caps"][str(c)]["gap_rel"] for c in (20000, 40000)})
    L = ["# Ruling 5b (derived): duality gap at 20k and 40k against G = 0.0374725623221707", ""]
    for sp in ("train", "val"):
        for c in (20000, 40000):
            s = out["cfg3_snapshot_solve"][sp][c]
            L.append(f"- configuration 3, Part M solve (snapshot), {sp} {s['n']}, at {c}: median {s['median']}, max {s['max']} "
                     f"({s['argmax']}), above G {s['n_above_G']}: " + ", ".join(f"{k} {v}" for k, v in s["above_G"].items()))
    L.append("- configuration 3, batch20k (val reference), above G: " + ", ".join(f"{s} {gb[s]}" for s in sorted(above, key=lambda s: -gb[s])))
    L.append("- configuration 3 val 40k continuation (report-assets bd56149): " + ", ".join(f"{k} {v['gap20']} -> {v['gap40']}" for k, v in out["cfg3_val_cap40k_continuation"].items()))
    L.append(f"- amir_adnan_096, soft step + confidence, first derivative: {d20['gap_rel']} at {d20['it']}, {d40['gap_rel']} at {d40['it']}")
    L.append(f"- amir_adnan_096, configuration 3 snapshot solve: {out['amir_adnan_096_cfg3_snapshot'][20000]} at 20k, {out['amir_adnan_096_cfg3_snapshot'][40000]} at 40k")
    OUTD.mkdir(parents=True, exist_ok=True)
    (OUTD / "B_iteration_gaps.json").write_text(json.dumps(out, indent=1, default=float))
    (OUTD / "B_iteration_gaps.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    for p in ("B_iteration_gaps.json", "B_iteration_gaps.md"):
        print(f"output {OUTD / p} sha256 {sha(OUTD / p)}")


if __name__ == "__main__":
    main()
