#!/usr/bin/env python3
"""Pipeline study, c_ceil / c_lvl evaluation (DECISIONS 95fef91), step 3: pool the per-split grades (eval/cceil_train,
eval/cceil_val; pipeline_eval rows) and report, with pipeline_eval's own scope_block / paired code:

  scopes  pooled 79 (60 train + 19 val without taiwei_cui_084), train 60, val without 084, val 20 (084 beside), the 42 /
          the 38 of the pooled 79
  runs    cfg3 (train a_cfg3.snapshot20k, val cfg3.batch20k), c (train stage1_rerank60's 20k solves, val info.c_long),
          c_ceil, c_lvl (20k, continued to 40k above G)
  pairs   c_ceil − c, c_lvl − c, c_ceil − cfg3, c_lvl − cfg3 (registered); c_lvl − c_ceil (information)
  extra   share of eligible shadow pairs relaxed only [0.5, 0.9) per arm, with its failure rate (eval/cceil/pair_relax.json,
          weights/export_pairs.json)
grade env:  training/grade.sh tools/cceil_pool.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_eval as PE  # noqa: E402

EV = PE.SHARED / "eval"
OUT = EV / "cceil"
NAMES = {"train": {"a_cfg3.snapshot20k": "cfg3", "c_tr": "c", "cceil": "c_ceil", "clvl": "c_lvl"},
         "val": {"cfg3.batch20k": "cfg3", "c_long": "c", "cceil": "c_ceil", "clvl": "c_lvl"}}
RUNS = ["cfg3", "c", "c_ceil", "c_lvl"]
PREFIX = "cceil"        # --prefix cfuse --arms c_fuse_q02 ... (eval names cfuse_train / cfuse_val; run name = arm name)
X084 = "taiwei_cui_084"
VS = []                 # --vs: extra reference arms (e2 evaluation: e_sobel_cont)


def main():
    import argparse
    global OUT, PREFIX
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix")
    ap.add_argument("--arms", nargs="*")
    ap.add_argument("--vs", nargs="*", default=[], help="extra reference arms (among --arms): each other arm minus each of these")
    ap.add_argument("--no-partial", action="store_true", help="skip the partial-relaxation table (arms without a weight R, e.g. the objmask arm)")
    a = ap.parse_args()
    VS[:] = a.vs
    if a.prefix:
        PREFIX = a.prefix
        OUT = EV / a.prefix
        NAMES["train"] = {"a_cfg3.snapshot20k": "cfg3", "c_tr": "c", **{x: x for x in a.arms}}
        NAMES["val"] = {"cfg3.batch20k": "cfg3", "c_long": "c", **{x: x for x in a.arms}}
        RUNS[:] = ["cfg3", "c"] + list(a.arms)
    rows = {r: {} for r in RUNS}
    split = {}
    for sp in ("train", "val"):
        R = json.loads((EV / f"{PREFIX}_{sp}" / "rows.json").read_text())
        for src, dst in NAMES[sp].items():
            for s, L in R[src].items():
                rows[dst][s] = L
                split[s] = sp
    st = PE.CM.split_table()
    grp = lambda s: "the38" if st[s]["set"] == "draw54" else "the42"
    train = sorted(s for s in split if split[s] == "train")
    val = sorted(s for s in split if split[s] == "val")
    pooled = train + [s for s in val if s != X084]
    scopes = {"pooled79": pooled, "train60": train, "val_without_084": [s for s in val if s != X084], "val20": val,
              "pooled79_the42": [s for s in pooled if grp(s) == "the42"], "pooled79_the38": [s for s in pooled if grp(s) == "the38"]}
    res = dict(scopes={k: len(v) for k, v in scopes.items()}, blocks={}, compare={}, partial={})
    for sc, im in scopes.items():
        res["blocks"][sc] = PE.scope_block(rows, list(RUNS), im, "cfg3", None, "weights")
        pairs = [(x, y) for x in RUNS[2:] for y in ("c", "cfg3")] + ([("c_lvl", "c_ceil")] if PREFIX == "cceil" else [])
        pairs += [(x, y) for y in VS for x in RUNS[2:] if x != y]
        for x, y in pairs:
            res["compare"].setdefault(f"{x} - {y}", {})[sc] = PE.paired(rows, x, y, im)
    # partial relaxation share among eligible shadow pairs at tau*
    rel = {} if a.no_partial else json.loads((OUT / "pair_relax.json").read_text())
    exp = json.loads((PE.CM.CODEBASE / "edge_pipeline" / "outputs" / "pipeline_study" / "weights" / "export_pairs.json").read_text())
    val_of = {"cfg3": lambda s: {r["id"]: r["value"] for r in exp[s]["a_cfg3"]},
              "c": lambda s: {r["id"]: r["value"] for r in exp[s]["c_disc_conf"]},
              **{x: (lambda s, x=x: {r["id"]: r["value"] for r in rel[s][x]}) for x in RUNS[2:]}}
    for sc in (() if a.no_partial else ("pooled79", "train60", "val_without_084", "val20")):
        for arm in RUNS:
            n = n_part = f_part = f_full = n_full = 0
            for s in scopes[sc]:
                v = val_of[arm](s)
                for x in rows[arm][s]:
                    if x["kind"] != "i" or not x["el0.30"]:
                        continue
                    n += 1
                    r = v[x["id"]]
                    if 0.5 <= r < 0.9:
                        n_part += 1
                        f_part += x["fail0.30"]
                    elif r >= 0.9:
                        n_full += 1
                        f_full += x["fail0.30"]
            res["partial"].setdefault(sc, {})[arm] = dict(n_i=n, share_partial=n_part / n, fail_partial=f_part / max(n_part, 1),
                                                         share_ge_0_9=n_full / n, fail_ge_0_9=f_full / max(n_full, 1))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    f = lambda d, sc=1.0: f"{d['value'] * sc:+.2f} [{d['ci'][0] * sc:+.2f}, {d['ci'][1] * sc:+.2f}]"
    L = [f"# {', '.join(RUNS[2:])}: pooled 79 and per split (prefix {PREFIX})", "",
         "| scope | run | S | ER_i | ER_m | Leak | Long-range | blocked |", "|---|---|---|---|---|---|---|---|"]
    for sc, B in res["blocks"].items():
        for r in RUNS:
            b = B["runs"][r]
            L.append(f"| {sc} | {r} | {b['S']['value']:.2f} | {100 * b['ER_i@0.30']['value']:.2f} | {100 * b['ER_m@0.30']['value']:.2f} | "
                     f"{100 * b['ER_s_random@0.30']['value']:.2f} | {100 * b['ER_d_R@0.30']['value']:.2f} | {b.get('blocked_by', '')} |")
    L += ["", "| pair | scope | ΔS | ΔER_i | ΔER_m | Δleak | Δlong-range | Δ mean E i |", "|---|---|---|---|---|---|---|---|"]
    for k, V in res["compare"].items():
        for sc, d in V.items():
            L.append(f"| {k} | {sc} | {f(d['split'])} | {f(d['ER_i'])} | {f(d['ER_m'])} | {f(d['leak'])} | {f(d['long_range'])} | {f(d['meanE_i'])} |")
    L += ["", "| scope | arm | eligible i | share relaxed only 0.5–0.9 | its fail rate | share ≥ 0.9 | its fail rate |", "|---|---|---|---|---|---|---|"]
    for sc, A in res["partial"].items():
        for arm, v in A.items():
            L.append(f"| {sc} | {arm} | {v['n_i']} | {100 * v['share_partial']:.1f} % | {100 * v['fail_partial']:.1f} % | "
                     f"{100 * v['share_ge_0_9']:.1f} % | {100 * v['fail_ge_0_9']:.1f} % |")
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
