"""Semantic class boundaries, follow-up (owner 2026-12-15; information only; val only; read-only; no solves):

    cd <repo>/training && env -u PYTHONPATH -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 \
        uv run --offline --frozen --project ../metrics python <abs path of this file>

1. The committed copy illumination_edge/report_assets/semantic/check/check.json is replaced by a summary: settings, per
   cell the pooled shares with intervals, the go flag, per-image counts, the count of boundary runs along illumination
   edges (per image n / px / boundary px; run lists dropped), per image the piece-variant counts (instance lists, medians
   and chained-pair lists dropped), and the adke_neel_083 named check. It records the full file
   (OUT/semantic/check/check.json, unchanged) by path and SHA-256, and asserts that hash is the one recorded in the
   96207e6 DECISIONS entry.
2. For the class-change t 0.3 region split (cls_t0.3_split) against the stored configuration 3 solve: per-image changes in
   lightness-like m, shadow (i) and total (i + m + d_R) eligible passes at tau 0.30, from OUT/semantic/report.json
   (semantic_report.py; grades from mt_grade.py semantic, gate differences 0), checked against grades_semantic.json.
   Paired image bootstrap of each pooled change exactly as Stage 6 (pipeline_eval.paired / scope_block): the same
   resampling idx = default_rng(pipeline_eval.SEED).integers(0, n, (pipeline_eval.B, n)) over the stage 6 scope's
   image order (val_without_084), the change = sum over the resampled images of (arm - stored), and pipeline_eval.ci
   (2.5 / 97.5 percentiles).
Writes OUT/semantic/followup/followup.md, followup.json and the slim check.json in the repository copy.
With the argument `firstpass`, only step 1 runs, for check/firstpass_check.json (the superseded first pass; full file
asserted against the 96207e6 hash 86f84fe5...).
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402

CP = PP.REPO
sys.path.insert(0, str(CP))
sys.path.insert(0, str(CP / "training" / "tools"))
import pipeline_eval as PE  # noqa: E402

SEM = MT.OUT / "semantic"
REPO_CHECK = Path(__file__).resolve().parent / "semantic" / "check" / "check.json"
FULL_SHA_96207E6 = "c6943f654952c4a47a4adc9c6c342a19b066fc231ab46f7a6d9fddd874e22643"
FIRSTPASS_SHA_96207E6 = "86f84fe5c66604f81410fab421e5a0597b9a09d0634a2ad18da657a903aa56b8"
ARM = "cls_t0.3_split"
KEYS = ("m_light", "i", "all")


def slim(name="check.json", expect=FULL_SHA_96207E6):
    full = SEM / "check" / name
    sha = hashlib.sha256(full.read_bytes()).hexdigest()
    assert sha == expect, f"full {name} changed: {sha}"
    c = json.loads(full.read_text())
    out = dict(note="summary of the full step 3 check; run lists, piece-instance lists and chained-pair lists dropped",
               full_file=dict(path=f"<Project>/report_assets/review/material_term/semantic/check/{name}", sha256=sha,
                              bytes=full.stat().st_size, recorded_in="DECISIONS.md entry of commit 96207e6"),
               settings=c["settings"], adke_neel_083=c["adke_neel_083"], cells={})
    drop = {"chained_over_d", "piece_medians", "piece_component_of", "piece_class_of"}
    for k, e in c["cells"].items():
        out["cells"][k] = dict(GO=e["GO"], pooled=e["pooled"], per_image=e["per_image"], runs_total=e["runs_total"],
                               runs_along={s: {q: v for q, v in r.items() if q != "runs"} for s, r in e["runs_along"].items()},
                               label_info={s: {q: v for q, v in li.items() if q not in drop} | ({"chained_over_d_n": len(li["chained_over_d"])} if "chained_over_d" in li else {})
                                           for s, li in e["label_info"].items()})
    if name.startswith("firstpass_"):
        out["note"] = "FIRST PASS (superseded before any solve; see semantic_common) - " + out["note"]
    (REPO_CHECK.parent / name).write_text(json.dumps(out, indent=1, default=float) + "\n")
    return sha


def main():
    if sys.argv[1:] == ["firstpass"]:      # owner 2026-12-15 (after dfb102f): slim the committed first-pass check the same way
        print("firstpass_check.json slimmed; full file", slim("firstpass_check.json", FIRSTPASS_SHA_96207E6))
        return
    sha = slim()
    rep = json.loads((SEM / "report.json").read_text())
    grades = json.loads((MT.OUT / "work" / "grades_semantic.json").read_text())["grades"]
    link = json.loads((MT.OUT / "sizing" / "work" / "link.json").read_text())
    S = json.loads((MT.PS / "eval" / "stage6" / "results.json").read_text())["scopes"]["val_without_084"]["images"]
    for s in S:
        MT.split_guard(s)
    a = rep["arms"][ARM]
    assert all(a["source"][s] == ARM for s in S), "every image must use the arm's own solve"
    st_pi = {s: None for s in S}

    def cnt(g, s):
        light = {k for k, v in link[s]["angle"].items() if v["cls"] == "lightness"}
        el = {k: p for k, p in g["pairs"].items() if p["eligible"] and p["kind"] in ("i", "m", "d_R")}
        return dict(m_light=sum(p["passed"] for k, p in el.items() if p["kind"] == "m" and k in light),
                    i=sum(p["passed"] for p in el.values() if p["kind"] == "i"),
                    all=sum(p["passed"] for p in el.values()))
    X = np.zeros((len(S), 3))
    Y = np.zeros((len(S), 3))
    rows = []
    for n, s in enumerate(S):
        x, y = cnt(grades[s][ARM], s), cnt(grades[s]["stored_cfg3"], s)
        r = a["per_image"][s]
        st_pi[s] = rep["arms"][ARM]["per_image"][s]
        assert x["m_light"] == r["m_light"][0] and x["i"] == r["i"][0] and x["all"] == r["i"][0] + r["m"][0] + r["d_R"][0], s
        X[n], Y[n] = [x[k] for k in KEYS], [y[k] for k in KEYS]
        rows.append(dict(stem=s, **{f"stored_{k}": int(y[k]) for k in KEYS}, **{f"arm_{k}": int(x[k]) for k in KEYS},
                         **{f"d_{k}": int(x[k] - y[k]) for k in KEYS}))
    idx = np.random.default_rng(PE.SEED).integers(0, len(S), (PE.B, len(S)))
    D = X - Y
    boots = D[idx].sum(1)                       # (B, 3): resampled sum of arm - stored = Σ arm − Σ stored on the same draw
    res = dict(arm=ARM, against="stored_cfg3", images=S, B=PE.B, seed=PE.SEED, full_check_sha256=sha, per_image=rows,
               pooled={k: dict(value=int(D[:, j].sum()), ci=PE.ci(boots[:, j]),
                               share_draws_le_0=float((boots[:, j] <= 0).mean())) for j, k in enumerate(KEYS)})
    od = SEM / "followup"
    od.mkdir(exist_ok=True)
    (od / "followup.json").write_text(json.dumps(res, indent=1, default=float))
    nm = dict(m_light="lightness-like m", i="shadow (i)", all="total (i + m + d_R)")
    L = [f"# Class-change t 0.3 region split vs stored configuration 3: per-image changes and paired bootstrap (val 19; information only)", "",
         f"Paired image bootstrap as Stage 6 (pipeline_eval: B {PE.B}, default_rng({PE.SEED}), stage 6 val_without_084 image order, "
         "percentiles 2.5 / 97.5 of the resampled sum of per-image changes).", "",
         "| change | pooled | 95 % CI | share of draws <= 0 |", "|---|---|---|---|"]
    for k in KEYS:
        p = res["pooled"][k]
        L.append(f"| {nm[k]} | {p['value']:+d} | [{p['ci'][0]:+.1f}, {p['ci'][1]:+.1f}] | {p['share_draws_le_0']:.3f} |")
    L += ["", "## Per image (stored -> arm, change)", "", "| image | lightness-like m | shadow | total |", "|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['stem']} | " + " | ".join(f"{r['stored_' + k]} -> {r['arm_' + k]} ({r['d_' + k]:+d})" for k in KEYS) + " |")
    L.append(f"| pooled | " + " | ".join(f"{int(Y[:, j].sum())} -> {int(X[:, j].sum())} ({int(D[:, j].sum()):+d})" for j in range(3)) + " |")
    (od / "followup.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
