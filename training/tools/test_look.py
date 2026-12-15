#!/usr/bin/env python3
"""Pipeline study, the single test look (end-of-study protocol 196a811; amended e3ff0f4, e1748bd, 11b2899). grade env.

    training/grade.sh tools/test_look.py --rows <eval>/rows.json --map cfg3=RUN final=RUN d=RUN c=RUN dmix=RUN reg=RUN \
        --final-name NAME [--final-kind weights|regions] --out DIR [--stems S ...]

Reads the per-pair rows pipeline_eval graded (one rows.json holding the six arms on the same images) and reports, with
pipeline_eval's own per_image / stats / scope_block code (image bootstrap, 2000, rng 0):
  primary    final candidate − configuration 3: ΔS with the paired 95% CI. Confirmed iff ΔS < 0 and the CI excludes 0.
  secondary  four hypotheses under Holm (family-wise 0.05), each p two-sided from the paired bootstrap
             2 × min(share ≤ 0, share ≥ 0), floored at 1/B:
               H1 d − c (S); H2 d + mix − d (S); H3 region candidate − d, long-range error; H4 region candidate − d (S)
  guards     every arm against configuration 3 (weights kind; the region candidate and a region final candidate in the
             regions kind), tolerance margin 0.5, as in the stages.
Validated on val rows (no test image) before the cutoff; the test look itself is run once, on the 20 test images.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_eval as PE  # noqa: E402

ROLES = ("cfg3", "final", "d", "c", "dmix", "reg")


def boot(rows, x, y, images, metric, scale):
    """Paired difference x − y of a stats() metric: value, 95% CI, two-sided bootstrap p (floored at 1/B)."""
    idx = np.random.default_rng(PE.SEED).integers(0, len(images), (PE.B, len(images)))
    Ax, Ay = PE.per_image(rows[x], images), PE.per_image(rows[y], images)
    v = float(PE.stats(Ax.sum(0))[metric] - PE.stats(Ay.sum(0))[metric]) * scale
    bs = (PE.stats(Ax[idx].sum(1))[metric] - PE.stats(Ay[idx].sum(1))[metric]) * scale
    bs = bs[np.isfinite(bs)]
    p = max(2 * min(float(np.mean(bs <= 0)), float(np.mean(bs >= 0))), 1.0 / PE.B)
    return dict(value=v, ci=np.percentile(bs, [2.5, 97.5]).tolist(), p=min(p, 1.0))


def holm(ps, alpha=0.05):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    rej, m, stop = [False] * len(ps), len(ps), False
    for k, i in enumerate(order):
        if not stop and ps[i] <= alpha / (m - k):
            rej[i] = True
        else:
            stop = True
    return rej


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--map", nargs="+", required=True, help="role=RUN for the roles " + ", ".join(ROLES))
    ap.add_argument("--final-name", required=True)
    ap.add_argument("--final-kind", default="weights", choices=("weights", "regions"))
    ap.add_argument("--stems", nargs="*")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = json.loads(Path(a.rows).read_text())
    m = dict(x.split("=", 1) for x in a.map)
    assert set(m) == set(ROLES), f"roles: {sorted(m)}"
    rows = {role: R[run] for role, run in m.items()}
    images = sorted(a.stems or rows["cfg3"].keys())
    for role in ROLES:
        missing = [s for s in images if s not in rows[role]]
        if missing:
            raise SystemExit(f"{role} ({m[role]}): no rows for {missing}")
    S = ("S", 1.0)
    LR = (f"ER_d_R@{PE.TS:.2f}", 100.0)
    out = dict(images=images, n_images=len(images), map=m, final_name=a.final_name)
    p = boot(rows, "final", "cfg3", images, *S)
    p["confirmed"] = bool(p["value"] < 0 and p["ci"][1] < 0)
    out["primary"] = p
    H = [("H1 d − c (S)", "d", "c", S), ("H2 d + mix − d (S)", "dmix", "d", S),
         ("H3 region candidate − d (long-range error)", "reg", "d", LR), ("H4 region candidate − d (S)", "reg", "d", S)]
    sec = [dict(name=n, **boot(rows, x, y, images, *mt)) for n, x, y, mt in H]
    for s_, r in zip(sec, holm([s_["p"] for s_ in sec])):
        s_["holm_reject"] = r
    out["secondary"] = sec
    # guards against configuration 3
    W = PE.scope_block(rows, ["cfg3", "final", "d", "c", "dmix"], images, "cfg3", None, "weights")
    G = PE.scope_block(rows, ["cfg3", "reg"] + (["final"] if a.final_kind == "regions" else []), images, "cfg3", None, "regions")
    out["guards"] = {role: dict(kind=("regions" if role == "reg" or (role == "final" and a.final_kind == "regions") else "weights"),
                                blocked_by=(G if role == "reg" or (role == "final" and a.final_kind == "regions") else W)["runs"][role]["blocked_by"],
                                tolerance=(G if role == "reg" or (role == "final" and a.final_kind == "regions") else W)["runs"][role]["tolerance"],
                                S=(W if role != "reg" else G)["runs"][role]["S"]["value"])
                     for role in ("final", "d", "c", "dmix", "reg")}
    out["S_cfg3"] = W["runs"]["cfg3"]["S"]["value"]
    od = Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    (od / "test_look.json").write_text(json.dumps(out, indent=1, default=float))
    f = lambda d: f"{d['value']:+.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]"
    L = [f"# Test look ({len(images)} images)", "", f"**Primary:** {a.final_name} − configuration 3: ΔS {f(p)} → "
         f"{'CONFIRMED' if p['confirmed'] else 'not confirmed'}", "",
         "| secondary (Holm, family-wise 0.05) | Δ [95% CI] | p | rejected |", "|---|---|---|---|"]
    for s_ in sec:
        L.append(f"| {s_['name']} | {f(s_)} | {s_['p']:.4f} | {s_['holm_reject']} |")
    L += ["", f"S configuration 3 {out['S_cfg3']:.2f}", "", "| arm | role | S | kind | blocked by |", "|---|---|---|---|---|"]
    for role, g in out["guards"].items():
        L.append(f"| {m[role]} | {role} | {g['S']:.2f} | {g['kind']} | {g['blocked_by']} |")
    (od / "test_look.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
