"""Item D: baselines on the pooled train + val without taiwei_cui_084 (79 images), point estimates only.

Input: <Project>/report_assets/retinex/eval/all80/results.json (its SHA-256 924b5b2f26bb96acabe1... is recorded in the
report-assets DECISIONS entry "Retinex baseline rows", 7c4eb85). The script checks the hash before reading.
Each ER_k in the tool is a pooled ratio of sums over the scope's eligible pairs (METRICS.md, Split's definition), and
train (60) and val_without_084 (19) are disjoint with union = the 79. So, exactly,
  ER_k(79) = (ER_k(train) * n_k(train) + ER_k(v19) * n_k(v19)) / (n_k(train) + n_k(v19)),
  S(79) = 100 * (ER_i + ER_m) / 2 at tau* 0.30; long-range = 100 * ER_d_R at tau* 0.30.
The fail counts ER * n are integers; the script rounds them to the nearest integer and checks |ER*n - round| < 1e-6.
CIs are not derivable (image bootstrap over the 79 needs per-image numerators; rows.json is not hash-verified).
Run: env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python D_pooled79_baselines.py
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import hashlib
import json

P = PP.root("report_assets") / "retinex" / "eval" / "all80" / "results.json"
PREFIX = "924b5b2f26bb96acabe1"
raw = open(P, "rb").read()
h = hashlib.sha256(raw).hexdigest()
assert h.startswith(PREFIX), h
print("input sha256", h)
d = json.loads(raw)
RUNS = ["a_cfg3.g_none.r_frozen", "trivial_all_R", "trivial_all_L", "retinex_classic_t0.08", "retinex_colour_y0.05_r0.02",
        "retinex_classic_t0.005", "retinex_colour_y0.05_r0.005", "retinex_classic_t0.16", "retinex_colour_y0.2_r0.02"]


def fails(scope, run, k):
    r = d["scopes"][scope]["runs"][run]
    n = r["n"][f"{k}@0.30"]
    x = r[f"ER_{k}@0.30"]["value"] * n
    assert abs(x - round(x)) < 1e-6, (scope, run, k, x)
    return int(round(x)), n


print("| run | S (79) | shadow failure % (79) | material failure % (79) | long-range error (79) | n i / m / d_R |")
print("|---|---|---|---|---|---|")
for run in RUNS:
    er, ns = {}, {}
    for k in ("i", "m", "d_R"):
        f1, n1 = fails("train", run, k)
        f2, n2 = fails("val_without_084", run, k)
        er[k] = (f1 + f2) / (n1 + n2)
        ns[k] = (f1 + f2, n1 + n2)
    S = 100 * (er["i"] + er["m"]) / 2
    print(f"| {run} | {S} | {100*er['i']} ({ns['i'][0]}/{ns['i'][1]}) | {100*er['m']} ({ns['m'][0]}/{ns['m'][1]}) | "
          f"{100*er['d_R']} ({ns['d_R'][0]}/{ns['d_R'][1]}) | {ns['i'][1]} / {ns['m'][1]} / {ns['d_R'][1]} |")
