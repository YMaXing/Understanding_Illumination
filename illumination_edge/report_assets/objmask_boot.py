"""Object masks, closing check: paired image bootstrap of the change in passes against the stored configuration 3 solve
(owner 2026-12-15; read-only; no solve; information only; val only; any numpy env):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

Arms: arm a (lambda_in 0), lambda_in 0.1, lambda_in 0.5. Per-image eligible pass counts (shadow i, material m, total = i + m + d_R,
tau 0.30) come from OUT/objmask/lam/report.json (objmask_lam_report.py; graded with the registered evaluator).
Bootstrap as Stage 6 (codebase-pipeline training/tools/pipeline_eval.py: B, SEED = 2000, 0; idx =
numpy.random.default_rng(SEED).integers(0, n, (B, n)) over the scope's images in their stage6 order; ci = the 2.5 / 97.5
percentiles of the finite resampled values). Scope: stage6 val_without_084 (19 images). Statistic: the pooled change in pass
counts, sum over images of (arm - stored); its resampled value sums the same per-image differences over each index row
(paired: both arms on the same resampled images). Also the share of resamples with change > 0 and < 0.
Writes OUT/objmask/lam/bootstrap.json and bootstrap.md.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402

B, SEED = 2000, 0                         # pipeline_eval.py line 45
ARMS = [("arm_a", "arm a (λ_in 0)"), ("lam0.1", "λ_in 0.1"), ("lam0.5", "λ_in 0.5")]


def ci(x):                                # pipeline_eval.ci
    x = x[np.isfinite(x)]
    return np.percentile(x, [2.5, 97.5]).tolist() if len(x) else [None, None]


def main():
    S = json.loads((MT.PS / "eval" / "stage6" / "results.json").read_text())["scopes"]["val_without_084"]["images"]
    for s in S:
        MT.split_guard(s)
    rep = json.loads((MT.OUT / "objmask" / "lam" / "report.json").read_text())["images"]
    n = len(S)
    idx = np.random.default_rng(SEED).integers(0, n, (B, n))

    def counts(arm, kind):
        if kind == "total":
            return np.array([sum(rep[s][arm][t][0] for t in ("i", "m", "d_R")) for s in S], float)
        return np.array([rep[s][arm][kind][0] for s in S], float)
    res = {}
    for arm, _ in ARMS:
        res[arm] = {}
        for kind in ("i", "m", "total"):
            d = counts(arm, kind) - counts("stored", kind)
            bs = d[idx].sum(1)
            res[arm][kind] = dict(value=float(d.sum()), ci=ci(bs), share_pos=float((bs > 0).mean()), share_neg=float((bs < 0).mean()),
                                  images_changed=int((d != 0).sum()))
    out = MT.OUT / "objmask" / "lam"
    (out / "bootstrap.json").write_text(json.dumps(dict(B=B, seed=SEED, scope="val_without_084", n_images=n, arms=res), indent=1))
    L = ["# Paired image bootstrap of the change in passes against stored (19 images; Stage 6's B 2000, default_rng(0); information only)", "",
         "| arm | shadow Δ [95 % CI] | material Δ [95 % CI] | total Δ [95 % CI] | P(total Δ > 0) |", "|---|---|---|---|---|"]
    for arm, lab in ARMS:
        r = res[arm]
        f = lambda x: f"{x['value']:+.0f} [{x['ci'][0]:+.0f}, {x['ci'][1]:+.0f}]"  # noqa: E731
        L.append(f"| {lab} | {f(r['i'])} | {f(r['m'])} | {f(r['total'])} | {r['total']['share_pos']:.3f} |")
    L += ["", "Images whose count changed (shadow / material / total): " +
          "; ".join(f"{lab} {res[a]['i']['images_changed']} / {res[a]['m']['images_changed']} / {res[a]['total']['images_changed']}" for a, lab in ARMS)]
    (out / "bootstrap.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
