"""Configuration 3 continuation (owner 2026-12-14; information only; val only; any numpy env):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file> prep|report

The 6 stored configuration 3 val solves above G (0.0374725623221707) were continued to 40,000 iterations exactly as
Stage 6 continued d and c: pipeline_study.py worker, variant "first" (configuration 3's pd_fast path with e2e_solve's
arguments), bundle a_cfg3.g_none.r_frozen, cap 40,000, snapshot at 20,000, from scratch (the d / c cap40k arm with the
configuration 3 bundle id; continuation/arm/). Solves: OUT/continuation/runs/a_cfg3.g_none.r_frozen.cap40k/.

prep:   composites of symlinks under OUT/continuation/composite/ (Stage 6's s6_d_long / s6_c_long targets for d / c;
        cfg3_20k = the stored batch_cfg3; cfg3_long = cfg3_20k with the 6 continued images swapped in), and the
        20,000-iteration snapshot of each continuation against the stored 20k solve (max |dx|, max |dc|).
report: reads OUT/continuation/eval_repro (Stage 6's runs, re-scored: must equal the registered values) and
        OUT/continuation/eval (cfg3_long in place of cfg3.batch20k), both from pipeline_eval.py (2000 image-bootstrap
        resamples, default_rng(0), per scope), and writes OUT/continuation/continuation.md / .json.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402

G = 0.0374725623221707
C = MT.OUT / "continuation"
RUN = C / "runs" / "a_cfg3.g_none.r_frozen.cap40k"
S6 = MT.PS / "eval" / "stage6" / "results.json"
STEMS = ("baskar_akilan_005", "adke_neel_026", "acharya_mrudula_094", "baskar_akilan_004", "visaria_keval_017", "amir_adnan_037")
SCOPES = ("val", "val_without_084")


def prep():
    r6 = json.loads(S6.read_text())
    val = r6["scopes"]["val"]["images"]
    conv = json.loads((MT.OUT / "work" / "stored_convergence.json").read_text())["cfg3"]
    above = sorted(x["stem"] for x in conv if x["gap"] > G)
    if sorted(STEMS) != above:
        raise SystemExit(f"the stored configuration 3 solves above G are {above}")
    comp = C / "composite" / "cfg3_long"
    comp.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in val:
        MT.split_guard(s)
        tgt = RUN / s if s in STEMS else MT.stored_run("cfg3", s)
        ln = comp / s
        if os.path.lexists(ln):
            if Path(os.readlink(ln)) != tgt:
                raise SystemExit(f"{ln} points elsewhere")
        else:
            os.symlink(tgt, ln)
    for s in STEMS:
        rec = json.loads((RUN / s / f"{s}_optimum.json").read_text())
        st = np.load(MT.stored_run("cfg3", s) / f"{s}_optimum.npz")
        sn = np.load(RUN / s / f"{s}_it20000.npz")
        z40 = np.load(RUN / s / f"{s}_optimum.npz")
        g20 = next(x["gap"] for x in conv if x["stem"] == s)
        rows.append(dict(stem=s, it=rec["it"], converged=rec.get("converged"), gap40=rec["gap_rel"], gap20_stored=g20,
                         snap20_dx_max=float(np.abs(sn["x"] - st["x"]).max()), snap20_dc_max=float(np.abs(sn["c"] - st["c"]).max()),
                         dlogR40_vs20_p999=float(np.quantile(np.abs(z40["log_R"] - st["log_R"]).mean(-1), 0.999)),
                         dlogR40_vs20_max=float(np.abs(z40["log_R"] - st["log_R"]).max())))
    (C / "work").mkdir(parents=True, exist_ok=True)
    (C / "work" / "prep.json").write_text(json.dumps(rows, indent=1, default=float))
    for r in rows:
        print(r)


def report():
    reg = json.loads(S6.read_text())
    rep = json.loads((C / "eval_repro" / "results.json").read_text())
    new = json.loads((C / "eval" / "results.json").read_text())
    prep_rows = json.loads((C / "work" / "prep.json").read_text())
    f = lambda v: "%+.2f [%+.2f, %+.2f]" % (v["value"], *v["ci"])  # noqa: E731
    out = dict(prep=prep_rows, scopes={})
    L = ["# Configuration 3 continued to 40,000 on its 6 val solves above G (information only; val)", "",
         "Solves: Stage 6's cap40k path (variant first, a_cfg3.g_none.r_frozen, cap 40,000, snapshot at 20,000).", "",
         "| image | stored 20k gap | 40k gap | met tolerance | 20k snapshot vs stored: max abs dx / dc | 40k vs stored log R: p99.9 / max abs |",
         "|---|---|---|---|---|---|"]
    for r in prep_rows:
        L.append(f"| {r['stem']} | {r['gap20_stored']:.4f} | {r['gap40']:.4f} | {r['converged']} | {r['snap20_dx_max']:.1e} / {r['snap20_dc_max']:.1e} | "
                 f"{r['dlogR40_vs20_p999']:.3f} / {r['dlogR40_vs20_max']:.3f} |")
    pairs = (("d − configuration 3", "final.d_long - cfg3.batch20k", "final.d_long - cfg3.long"),
             ("c − configuration 3", "info.c_long - cfg3.batch20k", "info.c_long - cfg3.long"),
             ("d − c", "final.d_long - info.c_long", "final.d_long - info.c_long"))
    L += ["", "S (100 × Split at τ* 0.30), paired differences with 95 % image-bootstrap CIs (2000 resamples, default_rng(0)).",
          "Registered = Stage 6 (pipeline_study/eval/stage6/results.json); re-scored = pipeline_eval.py on the same runs (must equal",
          "registered); continued = configuration 3 with its 6 solves above G at 40,000.", ""]
    for sc in SCOPES:
        L += [f"## {sc} ({len(new['scopes'][sc]['images'])} images)", "",
              "| difference | registered | re-scored (check) | with configuration 3 continued |", "|---|---|---|---|"]
        out["scopes"][sc] = {}
        for lab, kr, kn in pairs:
            if kr.startswith("final.d_long - info"):
                vr = reg["compare"][kr][sc]["split"]
            else:
                vr = reg["scopes"][sc]["runs"][kr.split(" - ")[0]]["vs_ref"]["S"]
            vp = rep["compare"][kr][sc]["split"]
            vn = new["compare"][kn][sc]["split"]
            out["scopes"][sc][lab] = dict(registered=vr, rescored=vp, continued=vn)
            L.append(f"| {lab} | {f(vr)} | {f(vp)} | {f(vn)} |")
        sr = {k: new["scopes"][sc]["runs"][k]["S"]["value"] for k in ("cfg3.batch20k", "cfg3.long", "final.d_long", "info.c_long")}
        out["scopes"][sc]["S"] = sr
        L += ["", "S: " + ", ".join(f"{k} {v:.2f}" for k, v in sr.items()), ""]
    (C / "continuation.json").write_text(json.dumps(out, indent=1, default=float))
    (C / "continuation.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def manifest():
    """Per composite and val image: the resolved run folder and the SHA-256 of the <stem>_optimum.npz pipeline_eval read;
    one combined SHA-256 per composite (of its sorted 'stem sha' lines). Writes OUT/continuation/runs_manifest.csv."""
    import csv
    import hashlib
    val = json.loads(S6.read_text())["scopes"]["val"]["images"]
    rows, comb = [], {}
    for k in ("cfg3_20k", "cfg3_long", "d_long", "c_long"):
        lines = []
        for s in val:
            d = (C / "composite" / k / s).resolve()
            h = MT.sha(d / f"{s}_optimum.npz")
            rows.append(dict(composite=k, stem=s, run_dir=str(d).replace(str(MT.PROJECT), "<Project>"), optimum_npz_sha256=h))
            lines.append(f"{s} {h}")
        comb[k] = hashlib.sha256("\n".join(sorted(lines)).encode()).hexdigest()
    with open(C / "runs_manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for k, v in comb.items():
        dirs = sorted({r["run_dir"].rsplit("/", 1)[0] for r in rows if r["composite"] == k})
        print(k, v, dirs)


if __name__ == "__main__":
    {"prep": prep, "report": report, "manifest": manifest}[sys.argv[1]]()
