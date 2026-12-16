"""Review of the shadow and same-surface pair results at tau 0.30 on val (metrics env; the evaluator, read-only):

    cd <repo>/training && env -u PYTHONPATH -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 \
        uv run --offline --frozen --project ../metrics python <this file>

Val only (the 20 val images of Stage 6); no test-split image or result is read. Re-grades the three Stage 6 val solves
per image (configuration 3 batch_cfg3 20k; d and c as Stage 6 scored them) with phase7l.grader -> core.api.Grader and
keeps every quantity the pass rule thresholds (core/pair_metrics.py judge): E and its widened tolerance, H and its
widened tolerance, the eligibility guards (se_noise vs tau / 3, ||Δ log I|| vs tau, patch validity). Gate: E, nI,
alpha and eligible / fail at 0.10 and 0.30 reproduce eval/stage6/rows.json on every pair, else nothing is written.

Writes <Project>/report_assets/review/val_pairs/: pairs_full.json, step2_adke_neel_074.md, step4_counts.md / .json.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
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
import phase7l as P7  # noqa: E402
import pipeline_eval as PE  # noqa: E402

PS = PP.root("pipeline_study")
OUT = PP.root("report_assets") / "review" / "val_pairs"
CFG3_DIR = PP.legacy("codebase") / "training" / "outputs" / "phase7m" / "M" / "batch_cfg3"
RUNS = {"cfg3": ("cfg3.batch20k", None), "d": ("final.d_long", "d_soft_conf.g_none.r_frozen"), "c": ("info.c_long", "c_disc_conf.g_none.r_frozen")}
NAME = {"cfg3": "configuration 3", "d": "d (soft step + confidence)", "c": "c (discrete + confidence)"}
TAUS = (0.10, 0.30)
T = 0.30
X084 = "taiwei_cui_084"
SCAL = ("id", "type", "kind", "pool", "lighting", "lit_end", "material", "illumination", "confidence", "used_in_loss", "ax", "ay", "ar", "bx",
        "by", "br", "length_px", "nI", "nR", "nL", "alpha", "E_kind", "E", "H_kind", "H", "H_I", "H_R", "H_L", "se_tex", "se_noise", "textured",
        "sigma_t", "fracA", "fracB", "invalid")
VEC = ("PA_I", "PB_I", "PA_R", "PB_R")
STEP2 = [("t=1795307079646", "cfg3 d c"), ("t=1795307082896", "d c"), ("t=1795307075980", "d"), ("t=1795222200461", "d"), ("t=1795387443282", "cfg3 d c")]


def same(a, b):
    if a is None or b is None:
        return a is None and b is None
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= 1e-9 * max(1.0, abs(a))


def f(x, nd=6):
    return "nan" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def main():
    res6 = json.loads((PS / "eval" / "stage6" / "results.json").read_text())
    rows_p = PS / "eval" / "stage6" / "rows.json"
    rows = json.loads(rows_p.read_text())
    val = res6["scopes"]["val"]["images"]
    assert len(val) == 20
    G = P7.grader("val", list(TAUS), images=val)
    assert sorted(G.stems) == sorted(val)
    cfg = G.cfg if hasattr(G, "cfg") else None
    full, files = {}, {}
    for k, (run, bundle) in RUNS.items():
        P, L = {}, {}
        for s in G.stems:
            it = res6["checks"][run][s]["it"]
            d = CFG3_DIR if bundle is None else PS / "runs" / (bundle + (".cap40k" if it == 40000 else ""))
            lR, lL, rec, fpath = PE.load_run(d, s)
            P[s], L[s] = lR, lL
            files.setdefault(k, {})[s] = dict(file=fpath, it=it, sha256=hashlib.sha256(Path(fpath).read_bytes()).hexdigest())
        res = G.grade(P, log_L=L)
        for p in res["pairs"]:
            r = p["rec"]
            row = {x: r.get(x) for x in SCAL}
            row.update({x: list(map(float, r[x])) for x in VEC})
            for t in TAUS:
                j = P7.J(p, t)
                row[f"J{t:.2f}"] = {x: j.get(x) for x in ("low_snr", "low_contrast", "input_excursion", "tolE_plain", "tolH_plain", "tolE_wide",
                                                          "tolH_wide", "pass_plain", "pass_wide", "exclusions")}
            full.setdefault(k, {}).setdefault(r["image"], []).append(row)
        print(k, "graded", flush=True)
    # gate against rows.json
    bad, n = [], 0
    for k, (run, _) in RUNS.items():
        for s in val:
            mine = {r["id"]: r for r in full[k][s] if not r["used_in_loss"]}
            for t_ in rows[run][s]:
                m = mine[t_["id"]]
                n += 1
                for x in ("E", "nI", "alpha"):
                    if not same(m[x], t_[x]):
                        bad.append(f"{k} {s} {t_['id']} {x}")
                for t in TAUS:
                    el = not m[f"J{t:.2f}"]["exclusions"]
                    fl = bool(el and not m[f"J{t:.2f}"]["pass_wide"])
                    if el != t_[f"el{t:.2f}"] or fl != t_[f"fail{t:.2f}"]:
                        bad.append(f"{k} {s} {t_['id']} el/fail {t}")
    print(f"gate: {n} rows, {len(bad)} differences")
    if bad:
        raise SystemExit("gate failed: " + "; ".join(bad[:10]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pairs_full.json").write_text(json.dumps(dict(rows_sha256=hashlib.sha256(rows_p.read_bytes()).hexdigest(), gate=dict(compared=n, differences=0),
                                                         files=files, pairs=full), allow_nan=True))

    # ---------------- step 2: adke_neel_074
    s = "adke_neel_074"
    by = {k: {r["id"]: r for r in full[k][s]} for k in RUNS}
    L_ = [f"# adke_neel_074: what the evaluator thresholds, per pair and arm (τ = {T:.2f})", "",
          "Re-graded with the evaluator on the Stage 6 val solves; reproduces eval/stage6/rows.json on every pair "
          f"({n} pair × arm rows). E = R_diff for shadow and same-surface pairs. The pass rule (core/pair_metrics.py:183):",
          "`ok = _le(rec[\"E\"], tE) and (not has_H or _le(rec[\"H\"], tH))`, with `_le(x, tol) = isfinite(x) and x <= tol` (:155–156),",
          "tE = tolE_wide = max(τ, 2.5 · se_tex) (:175) and tH = tolH_wide = max(τ, H_I) + 1e-5 (:178, :180) for shadow, same-surface and "
          "same-material distant pairs; tE = tH = τ for material pairs.", ""]
    for pid, arms in STEP2:
        r0 = by["cfg3"][pid]
        L_ += [f"## {pid} ({'shadow' if r0['kind'] == 'i' else 'same surface, ' + str(r0['pool'])}; A ({r0['ax']}, {r0['ay']}), B ({r0['bx']}, {r0['by']}), "
               f"r {r0['ar']}; length {r0['length_px']:.1f} px; lit end {r0.get('lit_end') or r0.get('lighting')})", "",
               "| arm | eligible | se_noise ≤ τ/3 (0.1) | ‖ΔlogI‖ (low contrast if ≤ τ) | E = R_diff | tolE_wide | E test | H_R | H_I | tolH_wide | H test | "
               "L_diff | result | rule line that returns fail |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k in ("cfg3", "d", "c"):
            r = by[k][pid]
            j = r[f"J{T:.2f}"]
            el = not j["exclusions"]
            eok = bool(np.isfinite(r["E"]) and r["E"] <= j["tolE_wide"])
            hok = bool(np.isfinite(r["H"]) and r["H"] <= j["tolH_wide"])
            fail = el and not j["pass_wide"]
            if not el:
                line = "not scored: " + ", ".join(j["exclusions"])
            elif not fail:
                line = "passes"
            else:
                parts = []
                if not eok:
                    parts.append(f"E {f(r['E'], 4)} > tolE_wide {f(j['tolE_wide'], 4)}: `_le(rec[\"E\"], tE)` is False (:183)")
                if not hok:
                    parts.append(f"H_R {f(r['H'], 4)} > tolH_wide {f(j['tolH_wide'], 5)}: `_le(rec[\"H\"], tH)` is False (:183)")
                line = "; ".join(parts)
            flag = "" if k in arms.split() else " (not in the list)"
            L_.append(f"| {NAME[k]}{flag} | {'yes' if el else 'no'} | {f(r['se_noise'], 4)} | {f(r['nI'], 4)} | {f(r['E'], 4)} | {f(j['tolE_wide'], 4)} | "
                      f"{'pass' if eok else 'FAIL'} | {f(r['H'], 4)} | {f(r['H_I'], 4)} | {f(j['tolH_wide'], 5)} | {'pass' if hok else 'FAIL'} | "
                      f"{f(r['nL'], 4)} | {'fail' if fail else ('pass' if el else 'not scored')} | {line} |")
        L_ += ["", f"se_tex {f(r0['se_tex'], 4)} (textured if > 0.0333: {r0['textured']}; profile smoothing σ_t {r0['sigma_t']} px); "
               f"patch valid fractions A {f(r0['fracA'], 3)}, B {f(r0['fracB'], 3)} (invalid if < 0.7).", ""]
    # material check
    L_ += ["## Material pairs: is the result (R_diff ≥ τ and L_diff < τ)?", "",
           "The evaluator's material rule is E = L_diff ≤ τ and H_L ≤ τ (plain τ; :183 with tE = tH = τ). It does not use R_diff.", "",
           "| arm | eligible m | pass | (R_diff ≥ τ and L_diff < τ) true | agree | L_diff ≤ τ | H_L ≤ τ |", "|---|---|---|---|---|---|---|"]
    for k in ("cfg3", "d", "c"):
        ms = [r for r in full[k][s] if r["kind"] == "m" and not r[f"J{T:.2f}"]["exclusions"]]
        ps = [bool(r[f"J{T:.2f}"]["pass_wide"]) for r in ms]
        hyp = [bool(r["nR"] >= T and r["nL"] < T) for r in ms]
        L_.append(f"| {NAME[k]} | {len(ms)} | {sum(ps)} | {sum(hyp)} | {sum(a == b for a, b in zip(ps, hyp))}/{len(ms)} | "
                  f"{sum(r['nL'] <= T for r in ms)} | {sum(bool(np.isfinite(r['H_L']) and r['H_L'] <= T) for r in ms)} |")
    (OUT / "step2_adke_neel_074.md").write_text("\n".join(L_) + "\n", encoding="utf-8")

    # ---------------- step 4: counts across val
    def block(stems):
        out = {}
        for k in RUNS:
            fl = [r for s_ in stems for r in full[k][s_] if r["kind"] == "i" and not r[f"J{T:.2f}"]["exclusions"] and not r[f"J{T:.2f}"]["pass_wide"]]
            out[k] = dict(failing=len(fl), failing_Rdiff_below_tau=sum(r["E"] < T for r in fl),
                          failing_profile_only=sum(bool(r["E"] <= r[f"J{T:.2f}"]["tolE_wide"]) for r in fl),
                          eligible=sum(1 for s_ in stems for r in full[k][s_] if r["kind"] == "i" and not r[f"J{T:.2f}"]["exclusions"]))
        for k in ("d", "c"):
            new = []
            for s_ in stems:
                ref = {r["id"]: r for r in full["cfg3"][s_]}
                for r in full[k][s_]:
                    if r["kind"] != "i" or r[f"J{T:.2f}"]["exclusions"]:
                        continue
                    r0 = ref[r["id"]]
                    if not r0[f"J{T:.2f}"]["exclusions"] and r0[f"J{T:.2f}"]["pass_wide"] and not r[f"J{T:.2f}"]["pass_wide"]:
                        new.append(r)
            out[f"new_{k}"] = dict(newly_failing=len(new), Rdiff_below_tau=sum(r["E"] < T for r in new),
                                   profile_only=sum(bool(r["E"] <= r[f"J{T:.2f}"]["tolE_wide"]) for r in new))
        return out
    scopes = {"val without 084 (19)": [x for x in val if x != X084], "val (20)": val}
    C = {sc: block(st) for sc, st in scopes.items()}
    (OUT / "step4_counts.json").write_text(json.dumps(C, indent=1))
    M = ["# Failing shadow results at τ 0.30 on val, and how many have R_diff < τ", "",
         "Eligible shadow pairs at τ 0.30, as Stage 6 scored them. \"R_diff < τ\" = E < 0.30. \"Magnitude passes\" = E ≤ tolE_wide (so the fail "
         "comes from the profile test alone).", ""]
    for sc in scopes:
        M += [f"## {sc}", "", "| arm | eligible | failing | of which R_diff < τ | of which magnitude passes (profile-only fail) |", "|---|---|---|---|---|"]
        for k in RUNS:
            b = C[sc][k]
            M.append(f"| {NAME[k]} | {b['eligible']} | {b['failing']} | {b['failing_Rdiff_below_tau']} | {b['failing_profile_only']} |")
        M += ["", "| newly failing against configuration 3 | count | of which R_diff < τ | of which magnitude passes |", "|---|---|---|---|"]
        for k in ("d", "c"):
            b = C[sc][f"new_{k}"]
            M.append(f"| {NAME[k]} | {b['newly_failing']} | {b['Rdiff_below_tau']} | {b['profile_only']} |")
        M.append("")
    (OUT / "step4_counts.md").write_text("\n".join(M) + "\n", encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
