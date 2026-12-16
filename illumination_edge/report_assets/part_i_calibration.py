"""Part I: calibration prep (registered in 5c6eb69; amendment 1 in 5507635, before computing). metrics env, numpy only.

For discrete + confidence, soft step + confidence and Sobel continuous: the exponent p with w' = w^p (w = 1 - r, the
arm's pair-run illumination weight) whose train i recall at rho 0.5 reaches the discrete candidate's. Primary target
(owner): the train value 92.79 %; the 96.6 % fits are kept, labelled secondary and unused. Amendment 1 adds: i recall on
val without 084 / val at the primary p, delta m false relaxation against the candidate with paired CIs, and the Sobel
continuous refit on its bundle weight (w_min per pair from pair_segments.py; relaxation 1 - w_min), which replaces the
pair-run fit in calibration.json if the two differ by more than 0.01. Nothing is adopted.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import hashlib
import json
import subprocess

import numpy as np

import pairs_data as PD
from ra_common import OUT, PROJECT, Part, table, rel

P = Part("I", "Calibration prep (weight-shaping exponent p)")
X, img, typ, thin, meta = PD.load(P)
SC = PD.scopes(P)
cres = P.json(*[PD.RESULTS["cand"][i] for i in (0, 2, 3)])["results"]["discrete_cand"]
seg = np.load(P.src(OUT / "sources" / "pair_segments.npz", "report-assets pair_segments.py (gate in pair_segments_gate.json)"))
X["cont_bundle"] = 1.0 - seg["sobel_bundle_wmin"]
ARMS = [("dconf", "c_disc_conf", "discrete + confidence"), ("sconf", "d_soft_conf", "soft step + confidence"),
        ("cont", "e_sobel_cont", "Sobel continuous (pair-run weight)"), ("cont_bundle", "e_sobel_cont", "Sobel continuous (bundle weight)")]
RHO = 0.5
SCOPES = ("train", "val_without_084", "val", "the42", "the38")

tr = np.isin(img, SC["train"])
i_tr = tr & (typ == "i")
cand_train_rec = float(np.mean(X["cand"][i_tr] >= RHO))
assert abs(cand_train_rec - cres["train"]["rho"]["0.5"]["recall"]) < 1e-12
cand_vw_rec = float(cres["val_without_084"]["rho"]["0.5"]["recall"])
TARGETS = {"primary_train_recall": cand_train_rec, "secondary_quoted_0.966": 0.966}


def shaped(r, p):
    return 1.0 - (1.0 - r) ** p


def recall_train(arm, p):
    return float(np.mean(shaped(X[arm][i_tr], p) >= RHO))


def search(arm, target):
    grid = np.exp(np.linspace(np.log(0.25), np.log(4.0), 25))
    rec = [recall_train(arm, p) for p in grid]
    if rec[0] >= target:
        return 0.25, grid, rec, "recall at p 0.25 already reaches the target (lower bound)"
    if rec[-1] < target:
        return 4.0, grid, rec, "recall at p 4 is below the target (upper bound)"
    k = next(i for i in range(len(grid) - 1) if rec[i] < target <= rec[i + 1])
    lo, hi = np.log(grid[k]), np.log(grid[k + 1])
    while hi - lo > 1e-9:
        mid = 0.5 * (lo + hi)
        if recall_train(arm, np.exp(mid)) >= target:
            hi = mid
        else:
            lo = mid
    return float(np.exp(hi)), grid, rec, None


def analytic(arm, target):
    r = X[arm][i_tr]
    n = len(r)
    k = int(np.ceil(target * n - 1e-9))
    # pair j qualifies iff (1 - r_j)^p <= 0.5, i.e. p >= ln 0.5 / ln(1 - r_j) (never when r_j = 0; r <= 0.95 stored)
    with np.errstate(divide="ignore"):
        pj = np.where(r <= 0, np.inf, np.log(0.5) / np.log1p(-np.minimum(r, 1 - 1e-15)))
    return float(np.sort(pj)[k - 1]), k, n


def readout(arm, p, sc):
    """i recall and m false relaxation at rho 0.5 (shaped by p, or unshaped if p is None), with image-bootstrap CIs, and
    for arms the paired difference arm - candidate (same resamples; ratio of per-image sums)."""
    sel, pi, cnt = PD.scope_setup(img, SC[sc])
    t = typ[sel]
    x = shaped(X[arm][sel], p) if p is not None else X[arm][sel]
    xc = X["cand"][sel]
    out = {}
    for ty, key in (("i", "i_recall"), ("m", "m_false_relax")):
        m = t == ty
        nI = len(SC[sc])
        hit = np.bincount(pi[m], weights=(x[m] >= RHO).astype(float), minlength=nI)
        hc = np.bincount(pi[m], weights=(xc[m] >= RHO).astype(float), minlength=nI)
        den = np.bincount(pi[m], minlength=nI).astype(float)
        b, bc, bd = cnt @ hit, cnt @ hc, cnt @ den
        out[key] = dict(v=float(hit.sum() / den.sum()), ci=PD.ci(b / bd), n=int(den.sum()))
        if arm != "cand":
            out[key + "_minus_cand"] = dict(v=float((hit.sum() - hc.sum()) / den.sum()), ci=PD.ci((b - bc) / bd))
    return out


res = {"targets": TARGETS, "candidate": {sc: readout("cand", None, sc) for sc in SCOPES}, "arms": {}}
for arm, aid, name in ARMS:
    res["arms"][arm] = {"arm_id": aid, "name": name, "column": PD.COLS["cont" if arm == "cont_bundle" else arm][1] if arm != "cont_bundle"
                        else "pipeline_study bundles e_sobel_cont.g_none.r_frozen w (per-pair min over the segment band)",
                        "unshaped": {sc: readout(arm, None, sc) for sc in SCOPES}, "fits": {}}
    for tk, tv in TARGETS.items():
        p, grid, rec, flag = search(arm, tv)
        pa, k, n = analytic(arm, tv)
        if flag is None and abs(np.log(p) - np.log(pa)) > 1e-6:
            P.mismatches.append(f"I {arm} {tk}: bisection p {p:.9f} differs from the analytic order statistic {pa:.9f}")
        res["arms"][arm]["fits"][tk] = dict(p=p, p_analytic=pa, k_of_n=[k, n], flag=flag, train_recall_at_p=recall_train(arm, p),
                                             grid=[float(g) for g in grid], grid_recall=rec,
                                             readouts={sc: readout(arm, p, sc) for sc in SCOPES})
pp_pair = res["arms"]["cont"]["fits"]["primary_train_recall"]["p"]
pp_bun = res["arms"]["cont_bundle"]["fits"]["primary_train_recall"]["p"]
replace = abs(pp_bun - pp_pair) > 0.01
res["sobel_bundle_rule"] = dict(p_pair_run=pp_pair, p_bundle=pp_bun, diff=pp_bun - pp_pair, bundle_replaces=replace)

# ---- calibration.json for Stage 5
head = subprocess.run(["git", "-C", str(PP.REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
cal = {
    "what": "weight-shaping exponent p, w' = w^p applied to the arm's illumination weight; prepared for Stage 5, nothing adopted",
    "registration": "report-assets 5c6eb69 (Calibration prep) and 5507635 (amendment 1: train target ruling, Sobel bundle refit)",
    "script": "illumination_edge/report_assets/part_i_calibration.py (+ pair_segments.py for the bundle minima)",
    "script_commit": head,
    "rho": RHO,
    "fit_scope": "train (60 images), pooled i pairs",
    "use": "Stage 5 uses arms.<arm>.p (the primary fit to the train target). The secondary fits are kept for the record and are not used.",
    "targets": {
        "primary_train_recall": {"value": cand_train_rec, "meaning": "discrete candidate's stored train i recall at rho 0.5 (continuous_screen discrete_cand); the calibration target (owner)"},
        "secondary_quoted_0.966": {"value": 0.966, "meaning": "an error in the run brief (the candidate's val-without-084 i recall); fitted for the record, UNUSED"},
    },
    "shaping_note": "pair-run weight w = 1 - r (a-d: 0.05 + 0.95(1 - R); e: max(1 - R, 0.05)); no clip applied to w^p (a 0.05 clip changes no count at rho 0.5). "
                    "Sobel continuous: p is fitted on its bundle weight 1 - 0.95 R when it differs from the pair-run fit by more than 0.01 (amendment 1).",
    "arms": {},
    "sources": {rel(k): v["sha256"] for k, v in P.sources.items()},
}
for arm, aid, name in ARMS[:3]:
    use = "cont_bundle" if (arm == "cont" and replace) else arm
    f = res["arms"][use]["fits"]
    e = {"name": name.split(" (")[0], "column": res["arms"][use]["column"], "p": f["primary_train_recall"]["p"],
         "fitted_on": "bundle weight (pipeline_study bundles, w_min per pair)" if use == "cont_bundle" else "pair-run weight (stored per-pair max relaxation)",
         "train_i_recall_at_p": f["primary_train_recall"]["train_recall_at_p"],
         "secondary_unused": {"p": f["secondary_quoted_0.966"]["p"], "train_i_recall_at_p": f["secondary_quoted_0.966"]["train_recall_at_p"],
                              "flag": f["secondary_quoted_0.966"]["flag"]}}
    if arm == "cont":
        fp = res["arms"]["cont"]["fits"]
        e["pair_run_fit_information"] = {"p": fp["primary_train_recall"]["p"], "secondary_unused_p": fp["secondary_quoted_0.966"]["p"]}
        e["bundle_vs_pair_run"] = res["sobel_bundle_rule"]
    cal["arms"][aid] = e
calp = PP.root("pipeline_study") / "manifests" / "calibration.json"
calp.write_text(json.dumps(cal, indent=1) + "\n")
cal_sha = hashlib.sha256(calp.read_bytes()).hexdigest()
res["calibration_json"] = dict(path=str(calp), sha256=cal_sha)
(OUT / "sources" / "I_calibration_results.json").write_text(json.dumps(res, indent=1))


def fmt(d):
    return f"{d['v'] * 100:.1f} [{d['ci'][0] * 100:.1f}, {d['ci'][1] * 100:.1f}]"


def fmtd(d):
    s = lambda v: f"{v * 100:+.1f}".replace("-", "−")
    return f"{s(d['v'])} [{s(d['ci'][0])}, {s(d['ci'][1])}]"


rows = []
for arm, aid, name in ARMS:
    f = res["arms"][arm]["fits"]["primary_train_recall"]
    rd = f["readouts"]
    rows.append([name, f"{f['p']:.4f}", f"{f['train_recall_at_p'] * 100:.2f}", fmt(rd["val_without_084"]["i_recall"]), fmt(rd["val"]["i_recall"]),
                 fmt(rd["train"]["m_false_relax"]), fmtd(rd["train"]["m_false_relax_minus_cand"]),
                 fmt(rd["val_without_084"]["m_false_relax"]), fmtd(rd["val_without_084"]["m_false_relax_minus_cand"]),
                 fmtd(rd["val"]["m_false_relax_minus_cand"])])
c = res["candidate"]
rows.append(["discrete candidate (reference)", "–", f"{c['train']['i_recall']['v'] * 100:.2f}", fmt(c["val_without_084"]["i_recall"]), fmt(c["val"]["i_recall"]),
             fmt(c["train"]["m_false_relax"]), "0", fmt(c["val_without_084"]["m_false_relax"]), "0", "0"])
sb = res["sobel_bundle_rule"]
files = table("I1_calibration_p",
              ["arm", "primary p", "train i recall % at p", "val w/o 084 i recall % [CI]", "val i recall % [CI]", "train m FR % [CI]",
               "train Δ m FR vs candidate (pp) [CI]", "val w/o 084 m FR % [CI]", "val w/o 084 Δ m FR vs candidate (pp) [CI]", "val Δ m FR vs candidate (pp) [CI]"], rows,
              "Calibration prep: primary p (w' = w^p) matching the discrete candidate's train i recall at ρ 0.5, 92.79 % (nothing adopted)",
              ["Registered in report-assets 5c6eb69, amendment 1 in 5507635 (both before computing). Shaped relaxation 1 − (1 − r)^p on the stored per-pair max relaxation r; "
               "Sobel continuous (bundle weight): r = 1 − (per-pair minimum of the bundle's w over the segment band).",
               "Target (owner): train 92.79 %. Stage 5 uses the primary p. The 96.6 % fits (an error in the brief) are in table I2 and calibration.json, labelled unused.",
               f"Sobel continuous: bundle fit p {sb['p_bundle']:.4f} vs pair-run fit {sb['p_pair_run']:.4f} (difference {sb['diff']:+.4f}); "
               + ("the bundle fit replaces the pair-run fit in calibration.json (|difference| > 0.01)." if sb["bundle_replaces"] else "within 0.01, so the pair-run fit stays."),
               "CIs: image bootstrap (2000, rng 0), p held fixed; Δ = arm − candidate on the same resamples. FR = m false relaxation.",
               f"calibration.json SHA-256 {cal_sha}."])
P.add("table", "I1_calibration_p",
      "Primary calibration p per arm: " + "; ".join(
          f"{name} p = {res['arms'][arm]['fits']['primary_train_recall']['p']:.3f} (val w/o 084 i recall "
          f"{res['arms'][arm]['fits']['primary_train_recall']['readouts']['val_without_084']['i_recall']['v'] * 100:.1f} %, Δ m FR vs candidate "
          f"train {res['arms'][arm]['fits']['primary_train_recall']['readouts']['train']['m_false_relax_minus_cand']['v'] * 100:+.1f} / val w/o 084 "
          f"{res['arms'][arm]['fits']['primary_train_recall']['readouts']['val_without_084']['m_false_relax_minus_cand']['v'] * 100:+.1f} pp)"
          for arm, _, name in ARMS) + ".", files, [str(k) for k in P.sources])
rows2 = []
for arm, aid, name in ARMS:
    f = res["arms"][arm]["fits"]["secondary_quoted_0.966"]
    rd = f["readouts"]
    rows2.append([name, f"{f['p']:.4f}" + (" (bound)" if f["flag"] else ""), f"{f['train_recall_at_p'] * 100:.2f}",
                  fmt(rd["train"]["m_false_relax"]), fmt(rd["val_without_084"]["m_false_relax"]), fmt(rd["val"]["m_false_relax"])])
    u = res["arms"][arm]["unshaped"]
    rows2.append([name + ", unshaped", "1", f"{u['train']['i_recall']['v'] * 100:.2f}", fmt(u["train"]["m_false_relax"]),
                  fmt(u["val_without_084"]["m_false_relax"]), fmt(u["val"]["m_false_relax"])])
files = table("I2_calibration_secondary_unused",
              ["arm", "p", "train i recall % at p", "train m FR % [CI]", "val w/o 084 m FR % [CI]", "val m FR % [CI]"], rows2,
              "For the record only: fits to the brief's erroneous 96.6 % (UNUSED), and each arm unshaped (p = 1)",
              ["The 96.6 % was the candidate's val-without-084 i recall, quoted in error as its train value; Stage 5 does not use these p."])
P.add("table", "I2_calibration_secondary_unused", "Secondary (unused) fits to 96.6 % and the unshaped arms, for the record.", files, [str(k) for k in P.sources])
P.notes.append(f"calibration.json written: {calp} (SHA-256 {cal_sha}).")
P.write()
print(json.dumps({a: {k: (round(v['p'], 4), round(v['p_analytic'], 4), v['flag'], round(v['train_recall_at_p'], 4)) for k, v in res['arms'][a]['fits'].items()} for a in res['arms']}, indent=1))
print(res["sobel_bundle_rule"])
