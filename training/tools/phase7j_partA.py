#!/usr/bin/env python3
"""Phase 7j Part A (grader env; METRICS.md "Phase 7j"): the grader's profile test on the Phase 7i class-7 pairs.
Read-only: the saved Vb__D32__clip solution, graded with profiles=True.

    taskset -c 0-3 training/grade.sh tools/phase7j_partA.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402
import phase7f_grade as FG  # noqa: E402

OUT = CM.OUT / "phase7j"
SIX = FG.SIX


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if str(CM.METRICS) not in sys.path:
        sys.path.insert(0, str(CM.METRICS))
    from core.api import Grader
    from core import profiles as PF
    c7 = {(r["image"], r["id"]) for r in json.loads((CM.OUT / "phase7i" / "phase7i.json").read_text())["per_pair"] if r["cls"] == 7 and not r["passed"]}
    sig = {(p["stem"], f"t={p['t']}"): p["sigma_b"] for p in json.loads((CM.EDGE / "outputs" / "phase7g" / "penumbra_pairs.json").read_text())["pairs"]}
    lab = json.loads((CM.EDGE / "outputs" / "phase4b" / "labels.json").read_text())
    edge = {(im["stem"], f"t={p['t']}"): p for im in lab["images"] for p in im["v11"]}
    G = Grader("train", images=SIX, keep_log_I=True)
    run = CM.OUT / "phase7g" / "runs" / "Vb__D32__clip"
    P = {s: G.log_I[s] - FG.Img("Vb", s, G.log_I[s]).logL(np.load(run / f"{s}.npz")["x"].astype(np.float64)) for s in SIX}
    res = G.grade(P, profiles=True)
    rows = []
    for p in res["pairs"]:
        rec = p["rec"]
        key = (rec["image"], rec["id"])
        if key not in c7:
            continue
        J = p["J"][0.1] if 0.1 in p["J"] else p["J"]["0.1"]
        pr = p["prof"]
        PA_R, PB_R, PA_I, PB_I = (np.array(rec[k]) for k in ("PA_R", "PB_R", "PA_I", "PB_I"))
        R, I, t = np.asarray(pr["R"]), np.asarray(pr["I"]), np.asarray(pr["t"])
        d = PB_R - PA_R
        dd = float(d @ d)
        s_ = np.clip(((R - PA_R) @ d) / dd, 0, 1) if dd > 0 else np.zeros(len(R))
        dist = PF.channel_norm(R - (PA_R + s_[:, None] * d))
        k = int(np.nanargmax(dist)) if np.isfinite(dist).any() else None
        dI = PB_I - PA_I
        shape = ((I - PA_I) @ dI) / float(dI @ dI) if float(dI @ dI) > 0 else np.zeros(len(I))
        R_hyp = PA_R + shape[:, None] * d
        H_hyp = PF.excursion(R_hyp, PA_R, PB_R)
        lp = edge.get(key)
        te = float(lp["edge_pos"]) if lp else None
        sb = sig.get(key)
        near = (k is not None and te is not None and sb is not None and abs(float(t[k]) - te) <= 3 * sb)
        E, H = float(rec["E"]), float(rec["H"])
        rows.append(dict(image=rec["image"], id=rec["id"], E=E, H=H, tolE=float(J["tolE_wide"]), tolH=float(J["tolH_wide"]),
                         fail_E=bool(E > J["tolE_wide"]), fail_H=bool(H > J["tolH_wide"]), t_peak=None if k is None else float(t[k]),
                         t_edge=te, sigma_b=sb, peak_within_3sigma_b=bool(near), H_image_shaped=H_hyp,
                         would_pass_image_shaped=bool(E <= J["tolE_wide"] and H_hyp <= J["tolH_wide"])))
    n = len(rows)
    out = dict(n=n, fail_magnitude=sum(r["fail_E"] for r in rows), fail_profile=sum(r["fail_H"] for r in rows),
               dip_or_bump_within_3sigma_b=sum(r["peak_within_3sigma_b"] for r in rows),
               would_pass_image_shaped=sum(r["would_pass_image_shaped"] for r in rows),
               median=dict(E=float(np.median([r["E"] for r in rows])), H=float(np.median([r["H"] for r in rows])),
                           tolH=float(np.median([r["tolH"] for r in rows])), H_image_shaped=float(np.median([r["H_image_shaped"] for r in rows]))),
               per_pair=rows)
    (OUT / "partA.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "per_pair"}, indent=1))


if __name__ == "__main__":
    main()
