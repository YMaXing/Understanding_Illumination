"""d - c on S with straddling pairs excluded (add-on to metric_geometry_straddle.py; information only; val; no change to
METRICS.md or any registered number). Metrics env:

    cd <Project>/codebase-pipeline/training && env -u PYTHONPATH -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 \
        uv run --offline --frozen --project ../metrics python <abs path of this file>

Same inputs, exclusion rule and bootstrap as metric_geometry_straddle.py. The paired difference d - c on S comes from
pipeline_eval.paired (the function Stage 6's --compare used; 'split' = S in points). Gate: registered
compare["final.d_long - info.c_long"][scope]["split"] (value and CI) reproduced in val and val_without_084, and the
d - cfg3 / c - cfg3 values of straddle_sensitivity.json reproduced, else nothing is written.
Writes review/metric_geometry/straddle_sensitivity/d_minus_c.{json,md} (the df8e584 files are not touched).
"""
import csv
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("mgs", HERE / "metric_geometry_straddle.py")
MS = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MS)
PE = MS.PE
REG_KEY = "final.d_long - info.c_long"


def main():
    res6 = json.loads(MS.RES6.read_text())
    rows = MS.rows_from_full(json.loads(MS.PAIRS.read_text())["pairs"])
    prev = json.loads((MS.OUT / "straddle_sensitivity.json").read_text())
    flags = {(r["image"], r["pair_id"]): {fac: r[f"straddle_{fac:g}"] for fac in MS.FACTORS} for r in csv.DictReader(MS.STRADDLE.open())}
    out = dict(inputs={p.name: MS.sha(p) for p in (MS.STRADDLE, MS.PAIRS, MS.RES6, MS.OUT / "straddle_sensitivity.json")},
               script=str(Path(__file__).resolve()), script_sha256=MS.sha(__file__), scopes={})
    n_gate = 0
    for sc in MS.SCOPES:
        images = res6["scopes"][sc]["images"]
        reg = res6["compare"][REG_KEY][sc]["split"]
        mine = PE.paired(rows, "d", "c", images)["split"]
        if not (MS.same(mine["value"], reg["value"]) and all(MS.same(a, b) for a, b in zip(mine["ci"], reg["ci"]))):
            raise SystemExit(f"gate: {sc} d - c {mine} vs registered {reg}")
        n_gate += 1
        S = dict(registered=mine, factors={})
        for fac in MS.FACTORS:
            drop = {k for k, v in flags.items() if v[fac] == "yes" and k[0] in images}
            kept = {a: {s: [r for r in R if (s, r["id"]) not in drop] for s, R in rows[a].items()} for a in MS.ARMS}
            for a in ("d", "c"):                                  # consistency with the df8e584 outputs
                p = PE.paired(kept, a, "cfg3", images)["split"]
                q = prev["scopes"][sc]["factors"][f"{fac:g}"]["excluded"][a]["vs_ref_S"]
                if not (MS.same(p["value"], q["value"]) and all(MS.same(x, y) for x, y in zip(p["ci"], q["ci"]))):
                    raise SystemExit(f"gate: {sc} f {fac} {a} - cfg3 {p} vs straddle_sensitivity.json {q}")
                n_gate += 1
            S["factors"][f"{fac:g}"] = PE.paired(kept, "d", "c", images)["split"]
        out["scopes"][sc] = S
    out["gate"] = dict(values_reproduced=n_gate)
    (MS.OUT / "d_minus_c.json").write_text(json.dumps(out, indent=1))
    f2 = lambda x: f"{x['value']:.2f} [{x['ci'][0]:.2f}, {x['ci'][1]:.2f}]"   # noqa: E731
    L = ["# d − c on S with straddling pairs excluded (information only)", "",
         f"pipeline_eval.paired, 2000 resamples, rng 0, scope image order as results.json. Gate: registered d − c "
         f"(compare '{REG_KEY}', split) in both scopes and the d − cfg3 / c − cfg3 values of straddle_sensitivity.json "
         f"reproduced ({n_gate} values). Undetermined pairs stay in.", "",
         "| variant | val (20) | val without 084 (19) |", "|---|---|---|",
         f"| registered | {f2(out['scopes']['val']['registered'])} | {f2(out['scopes']['val_without_084']['registered'])} |"]
    for fac in MS.FACTORS:
        L.append(f"| straddle f {fac:g} excluded | {f2(out['scopes']['val']['factors'][f'{fac:g}'])} | "
                 f"{f2(out['scopes']['val_without_084']['factors'][f'{fac:g}'])} |")
    (MS.OUT / "d_minus_c.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
