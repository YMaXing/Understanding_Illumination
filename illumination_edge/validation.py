#!/usr/bin/env python3
"""Validation scorer for the frozen Step-3 candidates (VALIDATION_PROTOCOL.md). One logged run on the 15 held-out
images, after owner approval; a dev dry run beforehand.

    illumination_edge/run.sh validation.py dryrun [--workers 6]   # dev v2 (10): frozen runner + scorer -> outputs/validation/dev_dryrun/
    illumination_edge/run.sh validation.py score  [--workers 6]   # held-out (15): refuses unless the protocol is APPROVED; once only

Detections: candidates_v2.py run (frozen; refuses if any frozen file changed) gives, per image, the baseline (frozen
step - material, soft map r0 2 / sigma 1), candidate1 and c1_h35, each with illum and w_illum.
Pairs: dev = the v2 snapshot (sky rule on, as dev scoring); held-out = the frozen held-out snapshot (frozen.json).
Per pair (from desc_<set>.json, image-only fields, SHA-256 in the log): weight |s(4)| (importance.pair_s) and the
located edge edge_pos (i/b: max |grad L_4|; m: the m_confusion boundary). Edge zone = band pixels within 1 px of the
A-B segment and within 2 px of edge_pos along it.
  centre form   recall: i+b with an illum pixel within 1 px of the segment; confusion_long: m pairs hit by contours >= 16 px.
  weight form   recall: i+b with w_illum < 0.5 somewhere in the edge zone; confusion_long: m pairs with an edge-zone pixel
                where w_illum < 0.5 and the nearest illum pixel lies on a contour >= 16 px (8-connected).
Pooled |s(4)|-weighted ratios over images; image bootstrap 2000 draws, seed 0, paired across variants; leave-one-image-
out ranges. D(lambda) = delta recall - lambda delta confusion_long.
  (a) primary   candidate1 vs baseline, weight form: adopted if the D(0.25) CI lower bound > 0 ("robust" if D(0.5)'s also is)
  (b) gated     only if (a) adopts: c1_h35 vs candidate1, adopted if the CI upper bound of delta weight confusion_long
                <= +0.01 and the point delta weight recall >= 0
  secondary     centre form for both; G26 lines: owner-verdict overlay (none on held-out), P-SAT / R-SAT pairs excluded.
"""

import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import distance_transform_edt

import common as C

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "VALIDATION_PROTOCOL.md"
VOUT = C.OUT / "validation"
HO = C.OUT / "heldout"
VARS = ("baseline", "candidate1", "c1_h35")
LAMS, LONG, NBOOT = (0.25, 0.5), 16, 2000
NI_MARGIN = 0.01


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def config(name):
    import pairs_score as PS
    if name == "heldout":
        F = json.loads((HO / "frozen.json").read_text())
        M = {i["stem"]: i for i in json.loads((HO / "manifest.json").read_text())["images"]}
        P = PS.read_pairs(F["csv"], exclude_sky=False)
        stems = list(F["included"])
        return dict(stems=stems, img={s: Path(M[s]["path"]) for s in stems}, isd={s: HO / "isd" / f"{s}_isd.tiff" for s in stems},
                    raw=HO / "det" / "step_raw", geom=HO / "geom" / "stage_b" / "geom_v1_1", pairs=[q for q in P if q["image"] in stems],
                    desc=C.OUT / "walkthrough" / "desc_heldout.json", pairs_file=F["csv"], overlay={})
    os.environ["PAIRS_SNAPSHOT"] = "v2"
    snap = PS.snapshot()[1]
    P = PS.read_pairs(snap["csv"])
    stems = [p.stem for p in C.list_images()]
    notes = json.loads((HERE / "walkthrough" / "case_notes.json").read_text())
    return dict(stems=stems, img={s: C.IMAGE_DIR / f"{s}.tif" for s in stems}, isd={s: C.ISD_DIR / f"{s}_isd.tiff" for s in stems},
                raw=C.OUT / "det" / "step_raw", geom=C.GEOM_DIR, pairs=[q for q in P if q["image"] in stems],
                desc=C.OUT / "walkthrough" / "desc_dev.json", pairs_file=snap["csv"],
                overlay={t: v["label_verdict"] for t, v in notes.items() if v.get("label_verdict")})


def band(q, shape, edge_pos):
    a = np.array([float(q["a_row"]), float(q["a_col"])])
    b = np.array([float(q["b_row"]), float(q["b_col"])])
    L = float(np.linalg.norm(b - a))
    u = (b - a) / max(L, 1e-9)
    H, W = shape
    r0, r1 = int(max(np.floor(min(a[0], b[0]) - 1), 0)), int(min(np.ceil(max(a[0], b[0]) + 1), H - 1))
    c0, c1 = int(max(np.floor(min(a[1], b[1]) - 1), 0)), int(min(np.ceil(max(a[1], b[1]) + 1), W - 1))
    rr, cc = np.mgrid[r0:r1 + 1, c0:c1 + 1]
    rr, cc = rr.ravel(), cc.ravel()
    t = (rr - a[0]) * u[0] + (cc - a[1]) * u[1]
    tc = np.clip(t, 0, L)
    ok = (np.hypot(rr - a[0] - tc * u[0], cc - a[1] - tc * u[1]) <= 1 + 1e-9) & (np.abs(t - edge_pos) <= 2)
    return rr[ok], cc[ok]


def _cells_one(job):
    cv2.setNumThreads(1)
    import major_edges as MJ
    import pairs_score as PS
    stem, det_dir, pairs, recs = job
    out = {}
    for v in VARS:
        z = np.load(Path(det_dir) / v / f"{stem}.npz")
        il, wi = z["illum"].astype(bool), z["w_illum"].astype(np.float32)
        lg = MJ.long_only(il, LONG)
        if il.any():
            _, (ir, ic) = distance_transform_edt(~il, return_indices=True)
            nl = lg[ir, ic]
        else:
            nl = np.zeros(il.shape, bool)
        cell = {}
        for q in pairs:
            r = recs[str(q["t"])]
            zr, zc = band(q, il.shape, r["edge_pos"])
            rel = wi[zr, zc] < 0.5
            cell[str(q["t"])] = dict(hit=bool(PS.near_segment(q, il)), hit_long=bool(PS.near_segment(q, lg)),
                                     wrel=bool(rel.any()), wrel_long=bool((rel & nl[zr, zc]).any()))
        out[v] = cell
    return stem, out


def scores(R, cells, stems, ref, var):
    """D(lambda) etc. for var vs ref over records R (list of dicts with t, image, type, w4)."""
    idx = np.random.default_rng(0).integers(0, len(stems), (NBOOT, len(stems)))
    si = {s: i for i, s in enumerate(stems)}

    def arr(v, kind, f):
        a = np.zeros((len(stems), 2))
        for r in R:
            if (kind == "rec") == (r["type"] != "m"):
                a[si[r["image"]]] += (r["w4"] * cells[v][r["t"]][f], r["w4"])
        return a

    rat = lambda a, sel=slice(None): a[sel, 0].sum() / max(a[sel, 1].sum(), 1e-12)
    bs = lambda a: a[idx, 0].sum(1) / np.maximum(a[idx, 1].sum(1), 1e-12)
    out = {}
    for form, fr, fc in (("weight", "wrel", "wrel_long"), ("centre", "hit", "hit_long")):
        A = {v: (arr(v, "rec", fr), arr(v, "conf", fc)) for v in (ref, var)}
        dr = rat(A[var][0]) - rat(A[ref][0])
        dc = rat(A[var][1]) - rat(A[ref][1])
        drb = bs(A[var][0]) - bs(A[ref][0])
        dcb = bs(A[var][1]) - bs(A[ref][1])
        o = dict(rec=(rat(A[ref][0]), rat(A[var][0])), conf=(rat(A[ref][1]), rat(A[var][1])),
                 drec=(dr, *np.percentile(drb, [2.5, 97.5])), dconf=(dc, *np.percentile(dcb, [2.5, 97.5])))
        for lam in LAMS:
            loo = []
            for k in range(len(stems)):
                keep = np.arange(len(stems)) != k
                loo.append((rat(A[var][0], keep) - rat(A[ref][0], keep)) - lam * (rat(A[var][1], keep) - rat(A[ref][1], keep)))
            o[f"D{lam}"] = (dr - lam * dc, *np.percentile(drb - lam * dcb, [2.5, 97.5]), min(loo), max(loo))
        out[form] = o
    return out


def report(name, stems, R, cells, overlay, sat_t, log, heldout):
    f3 = lambda t: f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]"
    fD = lambda t: f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]; LOO {t[3]:+.4f} to {t[4]:+.4f}"
    L = [f"# Validation scoring: {name}", "", f"Run {log['at']}; protocol SHA-256 `{log['protocol_sha256']}`; "
         f"descriptors `{log['desc_sha256'][:16]}…`; pairs `{log['pairs_sha256'][:16]}…`. {len(stems)} images, "
         f"{sum(r['type'] != 'm' for r in R)} i+b and {sum(r['type'] == 'm' for r in R)} m pairs.", ""]
    P = scores(R, cells, stems, "baseline", "candidate1")
    w = P["weight"]
    a_pass = w["D0.25"][1] > 0
    grade = ("adopted (robust)" if a_pass and w["D0.5"][1] > 0 else "adopted (recall-first only)" if a_pass else "not adopted")
    L += ["## (a) Primary: candidate 1 vs frozen step − material (weight form)", "",
          f"**Outcome: {grade}.**", "",
          "| form | recall: baseline → candidate 1 | conf_long: baseline → candidate 1 | Δrecall [CI] | Δconf_long [CI] | D(0.25) [CI]; LOO | D(0.5) [CI]; LOO |",
          "|---|---|---|---|---|---|---|"]
    for form in ("weight", "centre"):
        o = P[form]
        L.append(f"| {form}{' (primary)' if form == 'weight' else ' (secondary)'} | {o['rec'][0]:.3f} → {o['rec'][1]:.3f} | {o['conf'][0]:.3f} → {o['conf'][1]:.3f} | "
                 f"{f3(o['drec'])} | {f3(o['dconf'])} | {fD(o['D0.25'])} | {fD(o['D0.5'])} |")
    L += ["", "### Secondary: G26 sensitivity lines (weight form D(0.25) / D(0.5))", ""]
    for nm, rl, drop in (("owner-verdict overlay" + ("" if overlay else " (none on this set)"), overlay, set()),
                         ("P-SAT / R-SAT pairs excluded", {}, sat_t)):
        R2 = []
        for r in R:
            if r["t"] in drop:
                continue
            if r["t"] in rl:
                r = dict(r, type=rl[r["t"]])
            R2.append(r)
        o = scores(R2, cells, stems, "baseline", "candidate1")["weight"]
        L.append(f"- {nm} ({len(R) - len(R2)} pairs dropped, {sum(r['t'] in rl for r in R)} relabelled): D(0.25) {fD(o['D0.25'])}; D(0.5) {fD(o['D0.5'])}")
    L += ["", "## (b) Gated secondary: C1 + H35 vs candidate 1 (non-inferiority, weight form)", ""]
    if heldout and not a_pass:
        L.append("Gate closed: (a) did not adopt candidate 1, so (b) is not tested (protocol §4).")
        b_out = "not tested"
    else:
        S = scores(R, cells, stems, "candidate1", "c1_h35")
        ws = S["weight"]
        b_pass = ws["dconf"][2] <= NI_MARGIN and ws["drec"][0] >= 0
        b_out = "adopted" if b_pass else "not adopted"
        L += [f"**Outcome: H35 {b_out}** (upper CI of Δ weight conf_long {ws['dconf'][2]:+.4f} vs margin +{NI_MARGIN}; "
              f"point Δ weight recall {ws['drec'][0]:+.4f} vs 0)." + ("" if heldout else " Dry run: the gate is evaluated regardless of (a)."), "",
              "| form | Δrecall [CI] | Δconf_long [CI] | D(0.25) [CI]; LOO | D(0.5) [CI]; LOO |", "|---|---|---|---|---|"]
        for form in ("weight", "centre"):
            o = S[form]
            L.append(f"| {form} | {f3(o['drec'])} | {f3(o['dconf'])} | {fD(o['D0.25'])} | {fD(o['D0.5'])} |")
    L += ["", "## Per image (weight form: recall / conf_long)", "", "| image | i+b | m | baseline | candidate 1 | C1 + H35 |", "|---|---|---|---|---|---|"]
    for s in stems:
        X = [r for r in R if r["image"] == s]
        ib, m = [r for r in X if r["type"] != "m"], [r for r in X if r["type"] == "m"]
        ws_ = lambda Y, v, f: sum(r["w4"] for r in Y if cells[v][r["t"]][f]) / max(sum(r["w4"] for r in Y), 1e-12)
        L.append(f"| {s} | {len(ib)} | {len(m)} | " + " | ".join(f"{ws_(ib, v, 'wrel'):.3f} / {ws_(m, v, 'wrel_long'):.3f}" for v in VARS) + " |")
    return L, dict(primary=grade, gated_h35=b_out)


def execute(setname, out, workers, heldout):
    cfg = config(setname)
    det = out / "det"
    cmd = [sys.executable, str(HERE / "candidates_v2.py"), "run", "--stems", *cfg["stems"], "--img-dir", "UNUSED",
           "--isd-dir", "UNUSED", "--raw-dir", str(cfg["raw"]), "--geom-dir", str(cfg["geom"]), "--out", str(det), "--workers", str(workers)]
    # images and ISD maps may live in different folders per stem: run the frozen runner per image folder
    groups = {}
    for s in cfg["stems"]:
        groups.setdefault((str(Path(cfg["img"][s]).parent), str(Path(cfg["isd"][s]).parent)), []).append(s)
    for (idir, sdir), ss in groups.items():
        c = list(cmd)
        c[c.index("--stems") + 1:c.index("--img-dir")] = ss
        c[c.index("--img-dir") + 1] = idir
        c[c.index("--isd-dir") + 1] = sdir
        subprocess.run(c, check=True)
    D = json.loads(Path(cfg["desc"]).read_text())["recs"]
    recs = {str(r["t"]): r for r in D}
    tq = {str(q["t"]) for q in cfg["pairs"]}
    if tq != set(recs):
        raise SystemExit(f"descriptor pairs differ from the snapshot: {len(tq ^ set(recs))} pairs")
    jobs = [(s, det, [q for q in cfg["pairs"] if q["image"] == s], recs) for s in cfg["stems"]]
    with ProcessPoolExecutor(workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        res = dict(ex.map(_cells_one, jobs))
    cells = {v: {t: c for s in res for t, c in res[s][v].items()} for v in VARS}
    R = [dict(t=str(r["t"]), image=r["image"], type=r["type"], w4=float(r["w4"])) for r in D]
    sat_t = {str(r["t"]) for r in D if r.get("class") in ("P-SAT", "R-SAT")}
    log = dict(at=dt.datetime.now().isoformat(timespec="seconds"), set=setname, stems=cfg["stems"],
               protocol_sha256=sha(PROTOCOL) if PROTOCOL.exists() else None, scorer_sha256=sha(__file__),
               desc_sha256=sha(cfg["desc"]), pairs_sha256=sha(cfg["pairs_file"]),
               manifests={v: sha(HERE / "frozen" / v / "MANIFEST.json") for v in ("candidate1", "c1_h35")})
    L, outcome = report(setname, cfg["stems"], R, cells, cfg["overlay"], sat_t, log, heldout)
    log["outcome"] = outcome
    (out / "report.md").write_text("\n".join(L) + "\n")
    (out / "cells.json").write_text(json.dumps(cells))
    (out / "log.json").write_text(json.dumps(log, indent=1))
    print("\n".join(L))


def cmd_dryrun(a):
    out = VOUT / "dev_dryrun"
    out.mkdir(parents=True, exist_ok=True)
    execute("dev", out, a.workers, heldout=False)


def cmd_score(a):
    text = PROTOCOL.read_text() if PROTOCOL.exists() else ""
    if not any(l.startswith("Status: APPROVED") for l in text.splitlines()[:12]):
        raise SystemExit("VALIDATION_PROTOCOL.md is not approved: refusing to touch the held-out images")
    need = {"scorer": sha(__file__), **{f"manifest {v}": sha(HERE / "frozen" / v / "MANIFEST.json") for v in ("candidate1", "c1_h35")},
            "held-out descriptors": sha(C.OUT / "walkthrough" / "desc_heldout.json")}
    miss = [k for k, h in need.items() if h not in text]
    if miss:
        raise SystemExit(f"the approved protocol does not quote the current SHA-256 of: {miss}")
    out = VOUT / "heldout"
    if out.exists():
        raise SystemExit(f"{out} exists: the held-out validation runs once only")
    cfg = config("heldout")
    absent = [str(p) for s in cfg["stems"] for p in (Path(cfg["img"][s]), Path(cfg["isd"][s]), cfg["raw"] / f"{s}.npz", cfg["geom"] / f"{s}.npz")
              if not Path(p).exists()]
    if absent:
        raise SystemExit(f"missing inputs: {absent[:5]}")
    out.mkdir(parents=True)
    execute("heldout", out, a.workers, heldout=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("dryrun", "score"):
        sub.add_parser(n).add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    cv2.setNumThreads(1)
    {"dryrun": cmd_dryrun, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
