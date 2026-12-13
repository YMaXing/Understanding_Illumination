"""Part I: calibration prep (registered in 5c6eb69, before computing). metrics env, numpy only.

For discrete + confidence, soft step + confidence and Sobel continuous: the exponent p with w' = w^p (w = 1 - r, the
arm's pair-run illumination weight) whose train i recall at rho 0.5 reaches the discrete candidate's. Primary target:
the stored train value (92.79 %); secondary: the 96.6 % quoted in the brief (= the candidate's val-without-084 value).
Writes <Project>/pipeline_study/manifests/calibration.json and the readouts. Nothing is adopted.
"""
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
ARMS = [("dconf", "c_disc_conf", "discrete + confidence"), ("sconf", "d_soft_conf", "soft step + confidence"),
        ("cont", "e_sobel_cont", "Sobel continuous")]
RHO = 0.5


def sel_scope(sc):
    sel = np.isin(img, SC[sc])
    return sel


tr = sel_scope("train")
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
    flag = None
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
    return float(np.exp(hi)), grid, rec, flag


def analytic(arm, target):
    r = X[arm][i_tr]
    n = len(r)
    k = int(np.ceil(target * n - 1e-9))
    # pair j qualifies iff (1 - r_j)^p <= 0.5, i.e. p >= ln 0.5 / ln(1 - r_j) (never when r_j = 0; r <= 0.95 stored)
    with np.errstate(divide="ignore"):
        pj = np.where(r <= 0, np.inf, np.log(0.5) / np.log1p(-np.minimum(r, 1 - 1e-15)))
    return float(np.sort(pj)[k - 1]), k, n


def readout(arm, p, sc):
    sel, pi, cnt = PD.scope_setup(img, SC[sc])
    t = typ[sel]
    x = shaped(X[arm][sel], p) if p is not None else X[arm][sel]
    out = {}
    for ty, key in (("i", "i_recall"), ("m", "m_false_relax")):
        m = t == ty
        hit = np.bincount(pi[m], weights=(x[m] >= RHO).astype(float), minlength=len(SC[sc]))
        den = np.bincount(pi[m], minlength=len(SC[sc])).astype(float)
        b = (cnt @ hit) / (cnt @ den)
        out[key] = dict(v=float(hit.sum() / den.sum()), ci=PD.ci(b), n=int(den.sum()))
    return out


SCOPES = ("train", "val_without_084", "val", "the42", "the38")
res = {"targets": TARGETS, "candidate": {sc: readout("cand", None, sc) for sc in SCOPES}, "arms": {}}
for arm, aid, name in ARMS:
    res["arms"][arm] = {"arm_id": aid, "name": name, "column": PD.COLS[arm][1], "unshaped": {sc: readout(arm, None, sc) for sc in SCOPES}, "fits": {}}
    for tk, tv in TARGETS.items():
        p, grid, rec, flag = search(arm, tv)
        pa, k, n = analytic(arm, tv)
        if flag is None and abs(np.log(p) - np.log(pa)) > 1e-6:
            P.mismatches.append(f"I {arm} {tk}: bisection p {p:.9f} differs from the analytic order statistic {pa:.9f}")
        res["arms"][arm]["fits"][tk] = dict(p=p, p_analytic=pa, k_of_n=[k, n], flag=flag, train_recall_at_p=recall_train(arm, p),
                                             grid=[float(g) for g in grid], grid_recall=rec,
                                             readouts={sc: readout(arm, p, sc) for sc in SCOPES})

# ---- calibration.json for Stage 5
head = subprocess.run(["git", "-C", str(PROJECT / "codebase-report"), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
cal = {
    "what": "weight-shaping exponent p, w' = w^p applied to the arm's illumination weight; prepared for Stage 5, nothing adopted",
    "registration": "report-assets 5c6eb69 (METRICS 'Calibration prep: weight-shaping exponent p ...'; DECISIONS same date)",
    "script": "illumination_edge/report_assets/part_i_calibration.py",
    "script_commit": head,
    "rho": RHO,
    "fit_scope": "train (60 images), pooled i pairs",
    "targets": {
        "primary_train_recall": {"value": cand_train_rec, "meaning": "discrete candidate's stored train i recall at rho 0.5 (continuous_screen discrete_cand)"},
        "secondary_quoted_0.966": {"value": 0.966, "meaning": "the value quoted in the run brief; it is the candidate's val-without-084 i recall at rho 0.5 (0.96574), not its train recall"},
    },
    "note": "The brief quotes the candidate's train i recall as 96.6 %; the stored train value is 92.79 % (96.6 % is val without 084). "
            "p is the primary (train-value) fit; p_secondary_0966 is the fit to the quoted number. Stage 5 should choose explicitly.",
    "shaping_note": "pair-run weight w = 1 - r (a-d: 0.05 + 0.95(1 - R); e: max(1 - R, 0.05)); no clip applied to w^p (a 0.05 clip changes no count at rho 0.5). "
                    "For Sobel continuous the bundle weight 1 - 0.95 R exceeds the pair-run weight by at most 0.05 R.",
    "arms": {},
    "sources": {rel(k): v["sha256"] for k, v in P.sources.items()},
}
for arm, aid, name in ARMS:
    f = res["arms"][arm]["fits"]
    cal["arms"][aid] = {"name": name, "column": PD.COLS[arm][1], "p": f["primary_train_recall"]["p"],
                        "p_secondary_0966": f["secondary_quoted_0.966"]["p"],
                        "train_i_recall_at_p": f["primary_train_recall"]["train_recall_at_p"],
                        "train_i_recall_at_p_secondary": f["secondary_quoted_0.966"]["train_recall_at_p"],
                        "flags": [x["flag"] for x in f.values() if x["flag"]]}
calp = PROJECT / "pipeline_study" / "manifests" / "calibration.json"
calp.write_text(json.dumps(cal, indent=1) + "\n")
cal_sha = hashlib.sha256(calp.read_bytes()).hexdigest()
res["calibration_json"] = dict(path=str(calp), sha256=cal_sha)
(OUT / "sources" / "I_calibration_results.json").write_text(json.dumps(res, indent=1))


def fmt(d):
    return f"{d['v'] * 100:.1f} [{d['ci'][0] * 100:.1f}, {d['ci'][1] * 100:.1f}]"


rows = []
for arm, aid, name in ARMS:
    for tk, lab in (("primary_train_recall", f"primary: train {cand_train_rec * 100:.2f} %"), ("secondary_quoted_0.966", "secondary: quoted 96.6 %")):
        f = res["arms"][arm]["fits"][tk]
        rd = f["readouts"]
        rows.append([name, lab, f"{f['p']:.4f}" + (" (bound)" if f["flag"] else ""), f"{f['train_recall_at_p'] * 100:.2f}",
                     fmt(rd["train"]["m_false_relax"]), fmt(rd["val_without_084"]["i_recall"]), fmt(rd["val_without_084"]["m_false_relax"]),
                     fmt(rd["val"]["i_recall"]), fmt(rd["val"]["m_false_relax"])])
    u = res["arms"][arm]["unshaped"]
    rows.append([name, "unshaped (p = 1)", "1", f"{u['train']['i_recall']['v'] * 100:.2f}", fmt(u["train"]["m_false_relax"]),
                 fmt(u["val_without_084"]["i_recall"]), fmt(u["val_without_084"]["m_false_relax"]), fmt(u["val"]["i_recall"]), fmt(u["val"]["m_false_relax"])])
c = res["candidate"]
rows.append(["discrete candidate (reference)", "–", "–", f"{c['train']['i_recall']['v'] * 100:.2f}", fmt(c["train"]["m_false_relax"]),
             fmt(c["val_without_084"]["i_recall"]), fmt(c["val_without_084"]["m_false_relax"]), fmt(c["val"]["i_recall"]), fmt(c["val"]["m_false_relax"])])
files = table("I1_calibration_p",
              ["arm", "target", "p", "train i recall % at p", "train m FR % [CI]", "val w/o 084 i recall % [CI]", "val w/o 084 m FR % [CI]",
               "val i recall % [CI]", "val m FR % [CI]"], rows,
              "Calibration prep: exponent p (w' = w^p) matching the discrete candidate's train i recall at ρ 0.5 (nothing adopted)",
              ["Registered in report-assets 5c6eb69 before computing. Stored per-pair max relaxation r; shaped relaxation 1 − (1 − r)^p.",
               f"Primary target = the candidate's stored train i recall {cand_train_rec * 100:.2f} %. The brief quoted 96.6 %, which is the candidate's "
               f"val-without-084 value ({cand_vw_rec * 100:.2f} %); it is fitted as the secondary target. Both p go to pipeline_study/manifests/calibration.json.",
               "p is the smallest value on [0.25, 4] whose train i recall reaches the target (log grid of 25, then bisection; equals the analytic order statistic).",
               "CIs: image bootstrap (2000, rng 0) with p held fixed. FR = m false relaxation.",
               f"calibration.json SHA-256 {cal_sha}."])
P.add("table", "I1_calibration_p",
      "Calibration p per arm: " + "; ".join(
          f"{name} p = {res['arms'][arm]['fits']['primary_train_recall']['p']:.3f} (train m FR "
          f"{res['arms'][arm]['fits']['primary_train_recall']['readouts']['train']['m_false_relax']['v'] * 100:.1f} %, val w/o 084 "
          f"{res['arms'][arm]['fits']['primary_train_recall']['readouts']['val_without_084']['m_false_relax']['v'] * 100:.1f} %)"
          for arm, _, name in ARMS)
      + f", against the candidate's {c['train']['m_false_relax']['v'] * 100:.1f} / {c['val_without_084']['m_false_relax']['v'] * 100:.1f} %; "
      "the secondary fit to the quoted 96.6 % is beside it.", files, [str(k) for k in P.sources])
P.notes.append(f"calibration.json written: {calp} (SHA-256 {cal_sha}).")
P.write()
print(json.dumps({a: {k: (round(v['p'], 4), round(v['p_analytic'], 4), v['flag'], round(v['train_recall_at_p'], 4)) for k, v in res['arms'][a]['fits'].items()} for a in res['arms']}, indent=1))
