"""Straddle sensitivity of the registered val comparison (read-only; information only; no change to METRICS.md or any
registered number). Metrics env:

    cd <repo>/training && env -u PYTHONPATH -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 \
        uv run --offline --frozen --project ../metrics python <abs path of this file>

Inputs: review/metric_geometry/followup4/straddle.csv (straddle flags at f 0.3 / 0.5 / 0.7), review/val_pairs/
pairs_full.json (per-pair evaluator records of configuration 3 = cfg3.batch20k, d = final.d_long, c = info.c_long on the
20 val images; equal to Stage 6's rows.json by its own gate) and pipeline_study/eval/stage6/results.json (registered
values). Aggregation is pipeline_eval's own: per_image, stats, ci; bootstrap 2000 resamples, default_rng(0) over the
scope's image list in results.json order; paired differences on the same resampled images (scope_block).

Gate: recomputed from pairs_full.json, S, ER_i, ER_m (value, CI, n) for each arm and the S difference against
configuration 3 (value, CI) equal results.json in both scopes (val, val_without_084), else nothing is written.

Then, for each f: pairs with straddle 'yes' at f are removed from every arm (undetermined and 'no' stay in); report
(1) eligible failing i / m pairs with a straddling patch per arm, (2) S, ER_i, ER_m beside the registered values,
(3) d - cfg3 and c - cfg3 on S with and without them. Writes review/metric_geometry/straddle_sensitivity/.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

PROJECT = PP.root("project")  # project folder (project_paths.py)
assert (PP.root("pipeline_study")).is_dir(), PROJECT
CP = PP.REPO
sys.path.insert(0, str(CP))
sys.path.insert(0, str(CP / "training" / "tools"))
import numpy as np  # noqa: E402
import pipeline_eval as PE  # noqa: E402

MGD = PP.root("report_assets") / "review" / "metric_geometry"
STRADDLE = MGD / "followup4" / "straddle.csv"
PAIRS = PP.root("report_assets") / "review" / "val_pairs" / "pairs_full.json"
RES6 = PP.root("pipeline_study") / "eval" / "stage6" / "results.json"
OUT = MGD / "straddle_sensitivity"
ARMS = {"cfg3": "cfg3.batch20k", "d": "final.d_long", "c": "info.c_long"}
REF = "cfg3"
FACTORS = (0.3, 0.5, 0.7)
SCOPES = ("val", "val_without_084")
TS = PE.TS
KEYS = ("S", f"ER_i@{TS:.2f}", f"ER_m@{TS:.2f}")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def same(a, b, tol=1e-9):
    if a is None or b is None:
        return a is None and b is None
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= tol * max(1.0, abs(a))


def rows_from_full(full):
    """{arm: {stem: [row]}} as pipeline_eval.grade builds them (used_in_loss pairs left out)."""
    out = {}
    for arm, imgs in full.items():
        for stem, recs in imgs.items():
            L = out.setdefault(arm, {}).setdefault(stem, [])
            for r in recs:
                if r["used_in_loss"]:
                    continue
                row = dict(id=r["id"], kind=r["kind"], E=r.get("E"), nI=r.get("nI"), alpha=r.get("alpha"))
                for t in PE.TAUS:
                    j = r[f"J{t:.2f}"]
                    el = not j["exclusions"]
                    row[f"el{t:.2f}"], row[f"fail{t:.2f}"] = el, bool(el and not j["pass_wide"])
                L.append(row)
    return out


def block(rows, images):
    """Values and CIs per arm, and paired differences against REF, exactly as scope_block computes them."""
    idx = np.random.default_rng(PE.SEED).integers(0, len(images), (PE.B, len(images)))
    A = {a: PE.per_image(rows[a], images) for a in ARMS}
    el = {a: A[a][:, [PE.col(t, k) + 1 for t in PE.TAUS for k in PE.KINDS]] for a in ARMS}
    for a in ARMS:
        if not np.array_equal(el[a], el[REF]):
            raise SystemExit(f"eligible pairs differ between {a} and {REF}")
    boots = {a: PE.stats(A[a][idx].sum(1)) for a in ARMS}
    out = {}
    for a in ARMS:
        v = PE.stats(A[a].sum(0))
        out[a] = {k: dict(value=float(v[k]), ci=PE.ci(boots[a][k])) for k in KEYS}
        out[a]["n"] = {k: int(A[a][:, PE.col(TS, k) + 1].sum()) for k in ("i", "m")}
        out[a]["fail"] = {k: int(A[a][:, PE.col(TS, k)].sum()) for k in ("i", "m")}
        if a != REF:
            vo = PE.stats(A[REF].sum(0))
            out[a]["vs_ref_S"] = dict(value=float(v["S"] - vo["S"]), ci=PE.ci(boots[a]["S"] - boots[REF]["S"]))
    return out


def main():
    res6 = json.loads(RES6.read_text())
    full = json.loads(PAIRS.read_text())
    rows = rows_from_full(full["pairs"])
    assert set(rows) == set(ARMS), rows.keys()
    # ---- gate against the registered values
    gate_n = 0
    reg = {}
    for sc in SCOPES:
        images = res6["scopes"][sc]["images"]
        b = block(rows, images)
        reg[sc] = b
        for a, run in ARMS.items():
            R = res6["scopes"][sc]["runs"][run]
            for k in KEYS:
                ok = same(b[a][k]["value"], R[k]["value"]) and all(same(x, y) for x, y in zip(b[a][k]["ci"], R[k]["ci"]))
                gate_n += 1
                if not ok:
                    raise SystemExit(f"gate: {sc} {a} {k} {b[a][k]} vs registered {R[k]}")
            for k in ("i", "m"):
                gate_n += 1
                if b[a]["n"][k] != R["n"][f"{k}@{TS:.2f}"]:
                    raise SystemExit(f"gate: {sc} {a} n {k}")
            if a != REF:
                V = R["vs_ref"]
                assert V["against"] == ARMS[REF]
                gate_n += 1
                if not (same(b[a]["vs_ref_S"]["value"], V["S"]["value"])
                        and all(same(x, y) for x, y in zip(b[a]["vs_ref_S"]["ci"], V["S"]["ci"]))):
                    raise SystemExit(f"gate: {sc} {a} vs_ref S {b[a]['vs_ref_S']} vs {V['S']}")
    print(f"gate: {gate_n} registered values reproduced", flush=True)
    # ---- straddle flags
    flags = {}
    for r in csv.DictReader(STRADDLE.open()):
        flags[(r["image"], r["pair_id"])] = {fac: r[f"straddle_{fac:g}"] for fac in FACTORS}
    known = {(s, r["id"]) for s, R in rows[REF].items() for r in R}
    missing = [k for k in flags if k not in known]
    if missing:
        raise SystemExit(f"straddle pairs not in pairs_full: {missing[:5]}")
    res = dict(inputs={p.name: sha(p) for p in (STRADDLE, PAIRS, RES6)}, script=str(Path(__file__).resolve()), script_sha256=sha(__file__),
               gate=dict(registered_values_reproduced=gate_n), arms=ARMS, scopes={})
    for sc in SCOPES:
        images = res6["scopes"][sc]["images"]
        S_sc = dict(registered=reg[sc], factors={})
        for fac in FACTORS:
            drop = {k for k, v in flags.items() if v[fac] == "yes" and k[0] in images}
            # (1) eligible failing i / m with a straddling patch, per arm
            cnt = {}
            for a in ARMS:
                c = {}
                for k in ("i", "m"):
                    el = [(s, r) for s in images for r in rows[a].get(s, []) if r["kind"] == k and r[f"el{TS:.2f}"]]
                    c[k] = dict(straddling_eligible=sum((s, r["id"]) in drop for s, r in el),
                                straddling_failing=sum((s, r["id"]) in drop and r[f"fail{TS:.2f}"] for s, r in el),
                                failing=sum(r[f"fail{TS:.2f}"] for s, r in el))
                cnt[a] = c
            kept = {a: {s: [r for r in R if (s, r["id"]) not in drop] for s, R in rows[a].items()} for a in ARMS}
            S_sc["factors"][f"{fac:g}"] = dict(n_dropped_pairs=len(drop),
                                                n_dropped_by_kind={k: sum(1 for (s, pid) in drop for r in rows[REF][s] if r["id"] == pid and r["kind"] == k)
                                                                   for k in ("i", "m")},
                                                counts=cnt, excluded=block(kept, images))
        res["scopes"][sc] = S_sc
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "straddle_sensitivity.json").write_text(json.dumps(res, indent=1))
    # ---- markdown
    def v(x, sc=1.0, nd=2):
        return f"{x['value'] * sc:.{nd}f} [{x['ci'][0] * sc:.{nd}f}, {x['ci'][1] * sc:.{nd}f}]"

    L = ["# Straddle sensitivity of the registered val comparison (information only)", "",
         f"Gate: {gate_n} registered values (S, ER_i, ER_m with CIs and n per arm; d − cfg3 and c − cfg3 on S with CIs; val and val "
         "without 084) reproduced from pairs_full.json with pipeline_eval's aggregation. Excluded = pairs whose crossing-point "
         "patch straddles the edge at f (d > f × s, followup4/straddle.csv) removed from every arm; undetermined pairs stay in. "
         "Arms: configuration 3 = cfg3.batch20k, d = final.d_long, c = info.c_long. Rates at τ 0.30; S in points, ER in %. "
         "95 % image-bootstrap CIs (2000, rng 0), paired on the same resampled images.", ""]
    for sc in SCOPES:
        R = res["scopes"][sc]
        L += [f"## {sc.replace('_', ' ')} ({len(res6['scopes'][sc]['images'])} images)", "",
              "### 1. Eligible failing pairs with a straddling patch", "",
              "| f | pairs removed (i / m) | arm | failing i: straddling / all | failing m: straddling / all | straddling eligible i / m |",
              "|---|---|---|---|---|---|"]
        for fac in FACTORS:
            F = R["factors"][f"{fac:g}"]
            for a in ARMS:
                c = F["counts"][a]
                L.append(f"| {fac:g} | {F['n_dropped_by_kind']['i']} / {F['n_dropped_by_kind']['m']} | {a} | {c['i']['straddling_failing']} / {c['i']['failing']} | "
                         f"{c['m']['straddling_failing']} / {c['m']['failing']} | {c['i']['straddling_eligible']} / {c['m']['straddling_eligible']} |")
        L += ["", "### 2. S, shadow and material failure rates", "",
              "| arm | variant | n i / m | S | ER_i (%) | ER_m (%) |", "|---|---|---|---|---|---|"]
        for a in ARMS:
            for lab, b in [("registered", R["registered"])] + [(f"straddle f {fac:g} excluded", R["factors"][f"{fac:g}"]["excluded"]) for fac in FACTORS]:
                x = b[a]
                L.append(f"| {a} | {lab} | {x['n']['i']} / {x['n']['m']} | {v(x['S'])} | {v(x[f'ER_i@{TS:.2f}'], 100, 1)} | {v(x[f'ER_m@{TS:.2f}'], 100, 1)} |")
        L += ["", "### 3. Paired differences on S against configuration 3", "", "| variant | d − cfg3 | c − cfg3 |", "|---|---|---|"]
        for lab, b in [("registered", R["registered"])] + [(f"straddle f {fac:g} excluded", R["factors"][f"{fac:g}"]["excluded"]) for fac in FACTORS]:
            L.append(f"| {lab} | {v(b['d']['vs_ref_S'])} | {v(b['c']['vs_ref_S'])} |")
        L.append("")
    (OUT / "README.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
