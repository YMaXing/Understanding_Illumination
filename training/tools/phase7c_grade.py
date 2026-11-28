#!/usr/bin/env python3
"""Phase 7c Part B grading (grader env; METRICS.md "Phase 7c" and "Part D").

    training/grade.sh tools/phase7c_grade.py --tag TAG

For every run record in outputs/phase7c/solve/<TAG>/*.json (from tools/phase7c_solve.py): grade a for each step
setting on its stems (Grader("train", images = the stems)), with log R = ℓI − a·n for the run's n kind. Reports Split,
ER_i, ER_m (+ D1 continuous errors, per-image breakdown), the B3 agreement criterion (max |Δa| < 0.01, Split within
0.005, both gaps ≤ the tolerance), and D3 (ER_m same vs different region; ER_i split vs unsplit; the arm's bundle group
ids at the pair-end centre pixels). Writes outputs/phase7c/grade_<TAG>.json.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training import common as CM  # noqa: E402
from training import grade as GR  # noqa: E402
from training import ncand as NC  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase7c_diag as DG  # noqa: E402


def d3(rows, regions, images):
    for r in rows:
        g = regions[r["image"]]
        r["same_region"] = bool(g[r["ay"], r["ax"]] == g[r["by"], r["bx"]])
    sel = dict(ER_m_same=lambda r: r["kind"] == "m" and r["same_region"], ER_m_diff=lambda r: r["kind"] == "m" and not r["same_region"],
               ER_i_unsplit=lambda r: r["kind"] == "i" and r["same_region"], ER_i_split=lambda r: r["kind"] == "i" and not r["same_region"])
    out = {}
    for k, f in sel.items():
        e = GR.er(rows, images, f)
        out[k] = dict(value=e["value"], ci=e["ci"], n=e["n"], k=int(sum(r["fail"] for r in rows if r["eligible"] and f(r))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    base = CM.OUT / "phase7c" / "solve" / a.tag
    if str(CM.METRICS) not in sys.path:
        sys.path.insert(0, str(CM.METRICS))
    from core.api import Grader
    out, graders = dict(tag=a.tag, runs=[]), {}
    for jf in sorted(base.glob("*.json")):
        R = json.loads(jf.read_text())
        args = R["args"]
        stems = tuple(args["stems"])
        CM.assert_allowed(stems[0])
        if stems not in graders:
            G = Grader("train", images=list(stems), keep_log_I=True)
            res = G.grade({s: G.log_I[s] for s in stems})
            graders[stems] = (G, DG.summary(res, DG.rows_full(res), list(stems)))
        G, trivial = graders[stems]
        out.setdefault("trivial", {})[",".join(stems)] = trivial
        n = {s: NC.n_map(args["n"], s) for s in stems}
        regions = {s: CM.loss_inputs(args["arm"], s)["regions"] for s in stems}
        rec = dict(run=jf.stem, args=args, settings={})
        for sv in args["s"]:
            amap = {s: np.load(base / jf.stem / f"{s}_s{sv:g}.npz")["a"] for s in stems}
            res = G.grade({s: GR.pred_from_a(G.log_I[s], amap[s], n[s]) for s in stems})
            rows = DG.rows_full(res)
            runs = [x for x in R["runs"] if x["s"] == sv]
            rec["settings"][str(sv)] = dict(DG.summary(res, rows, list(stems)), D3=d3(rows, regions, list(stems)),
                                            gaps={x["stem"]: x["gap"]["rel"] for x in runs}, converged={x["stem"]: x["converged"] for x in runs},
                                            gap_box_registered={x["stem"]: x["gap_box_registered"]["rel"] for x in runs},
                                            seconds={x["stem"]: x["seconds"] for x in runs}, it={x["stem"]: x["it"] for x in runs})
        S = rec["settings"]
        if len(S) == 2:
            k1, k2 = list(S)
            da = max(R["agreement"][s]["max_abs_da"] for s in stems)
            dsplit = abs(S[k1]["split"]["value"] - S[k2]["split"]["value"])
            gaps_ok = all(S[k]["converged"][s] for k in S for s in stems)
            rec["agreement"] = dict(max_abs_da=da, split_diff=dsplit, gaps_ok=gaps_ok, da_ok=da < 0.01, split_ok=dsplit <= 0.005,
                                    unique=bool(da < 0.01 and dsplit <= 0.005 and gaps_ok), per_image=R["agreement"])
        out["runs"].append(rec)
        s1 = S[str(args["s"][0])]
        print(jf.stem, "| split %.4f ER_i %.4f ER_m %.4f | E_i med %.3f E_m med %.3f" % (s1["split"]["value"], s1["ER_i"]["value"], s1["ER_m"]["value"],
              s1["E_i"]["median"], s1["E_m"]["median"]), "| agreement", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.get("agreement", {}).items() if k != "per_image"},
              "| D3", {k: round(v["value"], 3) if v["value"] == v["value"] else None for k, v in s1["D3"].items()}, flush=True)
    (CM.OUT / "phase7c" / f"grade_{a.tag}.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
