#!/usr/bin/env python3
"""Validation scorer for the frozen Step-3 candidates (VALIDATION_PROTOCOL.md). One logged run on the 15 held-out
images, after owner approval; a dev dry run and a dev-only power estimate beforehand.

    illumination_edge/run.sh validation.py dryrun [--workers 6]   # dev v2 (10): frozen runner + scorer -> outputs/validation/dev_dryrun/
    illumination_edge/run.sh validation.py power                  # dev only: resample 10 -> 15 images (needs the dry run)
    illumination_edge/run.sh validation.py pin                    # write heldout_frozen/validation_inputs.json (SHA-256 only)
    illumination_edge/run.sh validation.py score  [--workers 6]   # held-out (15): refuses unless the protocol is APPROVED; once only

Detections: candidates_v2.py run (frozen; refuses if any frozen file changed) gives, per image, the baseline (frozen
step - material, soft map r0 2 / sigma 1), candidate1 and c1_h35, each with illum and w_illum.
Pairs: dev = the v2 snapshot (sky rule on, as dev scoring); held-out = the frozen held-out snapshot (frozen.json).
Per pair, from the tracked descriptor copy (heldout_frozen/desc_heldout.json; dev walkthrough/desc_dev_frozen.json;
the scorer refuses if it differs from the outputs/walkthrough copy): weight |s(4)| (importance.pair_s) and the located
edge edge_pos (i/b: max |grad L_4|; m: the m_confusion boundary), both image-only. Edge zone = band pixels within
1 px of the A-B segment and within 2 px of edge_pos along it.
  centre form   recall: i+b with an illum pixel within 1 px of the segment; confusion_long: m pairs hit by contours >= 16 px.
  weight form   recall: i+b with w_illum < 0.5 somewhere in the edge zone; confusion_long: m pairs with an edge-zone pixel
                where w_illum < 0.5 and the nearest illum pixel lies on a contour >= 16 px (8-connected).
Pooled |s(4)|-weighted ratios over images; image bootstrap 2000 draws, seed 0, paired across variants; leave-one-image-
out ranges. D(lambda) = delta recall - lambda delta confusion_long.
  (a) primary   candidate1 vs baseline, weight form: "adopted (robust)" if the D(0.25) and D(0.5) CI lower bounds are > 0,
                "adopted (recall-first only)" if only D(0.25)'s is, else "not adopted". Either adopted grade opens (b).
  (b) gated     c1_h35 vs candidate1 (non-inferiority, margin +0.01 on the CI upper bound of delta weight confusion_long):
                the rule passes when that bound holds and the point delta weight recall >= 0; then "adopted
                (non-inferior; benefit observed)" if delta weight recall > 0, else "adopted (non-inferior; no
                measurable benefit)" (the report says whether any pixels / pairs changed); if the bound fails, "not
                adopted (non-inferiority failed)". H35 only releases material pixels, so its illum mask contains
                candidate 1's (checked per image) and delta recall >= 0 by construction.
  secondary     centre form for both; G26 lines: owner-verdict overlay (none on held-out), P-SAT / R-SAT pairs excluded.
  no decision   absolute recall / confusion_long per variant (both forms); harm (|s|-weighted share of m pairs) under
                the zone / strict / weight rules, now (geom_v1_1 w) and with the Laplacian restricted (min(depth, fold)).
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
from scipy.ndimage import distance_transform_edt

import common as C

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "VALIDATION_PROTOCOL.md"
VOUT = C.OUT / "validation"
HO = C.OUT / "heldout"
INPUTS = HERE / "heldout_frozen" / "validation_inputs.json"
VARS = ("baseline", "candidate1", "c1_h35")
LAMS, LONG, NBOOT = (0.25, 0.5), 16, 2000
NI_MARGIN = 0.01
FIELDS = ("hit", "hit_long", "wrel", "wrel_long")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def config(name):
    import pairs_score as PS
    if name == "heldout":
        F = json.loads((HO / "frozen.json").read_text())
        M = {i["stem"]: i for i in json.loads((HO / "manifest.json").read_text())["images"]}
        P = PS.read_pairs(F["csv"], exclude_sky=False)
        stems = list(F["included"])
        cfg = dict(stems=stems, img={s: Path(M[s]["path"]) for s in stems}, isd={s: HO / "isd" / f"{s}_isd.tiff" for s in stems},
                   raw=HO / "det" / "step_raw", geom=HO / "geom" / "stage_b" / "geom_v1_1", pairs=[q for q in P if q["image"] in stems],
                   desc=HERE / "heldout_frozen" / "desc_heldout.json", desc_mirror=C.OUT / "walkthrough" / "desc_heldout.json",
                   pairs_file=F["csv"], overlay={})
    else:
        os.environ["PAIRS_SNAPSHOT"] = "v2"
        snap = PS.snapshot()[1]
        P = PS.read_pairs(snap["csv"])
        stems = [p.stem for p in C.list_images()]
        notes = json.loads((HERE / "walkthrough" / "case_notes.json").read_text())
        cfg = dict(stems=stems, img={s: C.IMAGE_DIR / f"{s}.tif" for s in stems}, isd={s: C.ISD_DIR / f"{s}_isd.tiff" for s in stems},
                   raw=C.OUT / "det" / "step_raw", geom=C.GEOM_DIR, pairs=[q for q in P if q["image"] in stems],
                   desc=HERE / "walkthrough" / "desc_dev_frozen.json", desc_mirror=C.OUT / "walkthrough" / "desc_dev.json",
                   pairs_file=snap["csv"], overlay={t: v["label_verdict"] for t, v in notes.items() if v.get("label_verdict")})
    cfg["inputs"] = {s: dict(image=Path(cfg["img"][s]), isd=Path(cfg["isd"][s]), step_raw=Path(cfg["raw"]) / f"{s}.npz",
                             geom=Path(cfg["geom"]) / f"{s}.npz") for s in cfg["stems"]}
    return cfg


def band(q, shape, edge_pos):
    """Edge-zone pixels and the position of every segment-band pixel (for the at-boundary test)."""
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
    return rr[ok], cc[ok], a, u


def _cells_one(job):
    cv2.setNumThreads(1)
    import major_edges as MJ
    import m_confusion as MC
    import pairs_score as PS
    stem, det_dir, geom_p, pairs, recs = job
    zg = np.load(geom_p)
    gw = zg["w"].astype(np.float32)
    H, W = gw.shape
    up = lambda x: cv2.resize(x.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    w_nl = np.minimum(up(zg["depth_w_net"]), up(zg["fold_w_net"]))
    out, masks = {}, {}
    for v in VARS:
        z = np.load(Path(det_dir) / v / f"{stem}.npz")
        il, wi = z["illum"].astype(bool), z["w_illum"].astype(np.float32)
        masks[v] = il
        lg = MJ.long_only(il, LONG)
        if il.any():
            _, (ir, ic) = distance_transform_edt(~il, return_indices=True)
            nl = lg[ir, ic]
        else:
            nl = np.zeros(il.shape, bool)
        cell = {}
        for q in pairs:
            r = recs[str(q["t"])]
            zr, zc, a, u = band(q, il.shape, r["edge_pos"])
            rel = wi[zr, zc] < 0.5
            e = dict(hit=bool(PS.near_segment(q, il)), hit_long=bool(PS.near_segment(q, lg)),
                     wrel=bool(rel.any()), wrel_long=bool((rel & nl[zr, zc]).any()))
            if q["type"] == "m":
                pts = MC.seg_hits(q, il)
                bp = pts[np.abs((pts[:, 0] - a[0]) * u[0] + (pts[:, 1] - a[1]) * u[1] - r["edge_pos"]) <= 2] if len(pts) else np.zeros((0, 2), int)
                at_b = bool(len(bp))
                for tag, gm in (("", gw), ("_nl", w_nl)):
                    cov = bool(len(zr) and (gm[zr, zc] < 0.5).any())
                    e["zone" + tag] = at_b and not cov
                    e["strict" + tag] = at_b and bool((gm[bp[:, 0], bp[:, 1]] >= 0.5).any())
                    e["weight" + tag] = bool(len(zr) and (rel & (gm[zr, zc] >= 0.5)).any())
            cell[str(q["t"])] = e
        out[v] = cell
    superset = bool(not (masks["candidate1"] & ~masks["c1_h35"]).any())
    return stem, out, (superset, int((masks["c1_h35"] ^ masks["candidate1"]).sum()))


def ratio_arrays(R, cells, stems, v, kind, f):
    si = {s: i for i, s in enumerate(stems)}
    a = np.zeros((len(stems), 2))
    for r in R:
        if (kind == "rec") == (r["type"] != "m"):
            a[si[r["image"]]] += (r["w4"] * cells[v][r["t"]][f], r["w4"])
    return a


def scores(R, cells, stems, ref, var):
    """D(lambda) etc. for var vs ref over records R (list of dicts with t, image, type, w4)."""
    idx = np.random.default_rng(0).integers(0, len(stems), (NBOOT, len(stems)))
    rat = lambda a, sel=slice(None): a[sel, 0].sum() / max(a[sel, 1].sum(), 1e-12)
    bs = lambda a: a[idx, 0].sum(1) / np.maximum(a[idx, 1].sum(1), 1e-12)
    out = {}
    for form, fr, fc in (("weight", "wrel", "wrel_long"), ("centre", "hit", "hit_long")):
        A = {v: (ratio_arrays(R, cells, stems, v, "rec", fr), ratio_arrays(R, cells, stems, v, "conf", fc)) for v in (ref, var)}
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


def h35_outcome(ws):
    """Section 4(b): the rule passes when the CI upper bound of delta weight confusion_long <= +0.01 and the point
    delta weight recall >= 0; the label then says whether delta recall > 0."""
    if ws["dconf"][2] <= NI_MARGIN and ws["drec"][0] >= 0:
        return "adopted (non-inferior; benefit observed)" if ws["drec"][0] > 0 else "adopted (non-inferior; no measurable benefit)"
    return "not adopted (non-inferiority failed)"


def report(name, stems, R, cells, overlay, sat_t, log, heldout, superset, pxdiff):
    f3 = lambda t: f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]"
    fD = lambda t: f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]; LOO {t[3]:+.4f} to {t[4]:+.4f}"
    label = "re-use validation (protocol §1)" if heldout else "dev dry run (development data; not an estimate)"
    L = [f"# Validation scoring: {name} — {label}", "", f"Run {log['at']}; protocol SHA-256 `{log['protocol_sha256']}`; "
         f"scorer `{log['scorer_sha256'][:16]}…`; descriptors `{log['desc_sha256'][:16]}…`; pairs `{log['pairs_sha256'][:16]}…`. "
         f"{len(stems)} images, {sum(r['type'] != 'm' for r in R)} i+b and {sum(r['type'] == 'm' for r in R)} m pairs.", ""]
    P = scores(R, cells, stems, "baseline", "candidate1")
    w = P["weight"]
    a_pass = w["D0.25"][1] > 0
    grade = ("adopted (robust)" if a_pass and w["D0.5"][1] > 0 else "adopted (recall-first only)" if a_pass else "not adopted")
    L += ["## (a) Primary: candidate 1 vs frozen step − material (weight form)", "",
          f"**Outcome: {grade}.**" + (" Test (b) is open." if a_pass else " Test (b) is closed."), "",
          "| form | recall: baseline → candidate 1 | conf_long: baseline → candidate 1 | Δrecall [CI] | Δconf_long [CI] | D(0.25) [CI]; LOO | D(0.5) [CI]; LOO |",
          "|---|---|---|---|---|---|---|"]
    for form in ("weight", "centre"):
        o = P[form]
        L.append(f"| {form}{' (primary)' if form == 'weight' else ' (secondary)'} | {o['rec'][0]:.3f} → {o['rec'][1]:.3f} | {o['conf'][0]:.3f} → {o['conf'][1]:.3f} | "
                 f"{f3(o['drec'])} | {f3(o['dconf'])} | {fD(o['D0.25'])} | {fD(o['D0.5'])} |")
    L += ["", "### Secondary: G26 sensitivity lines (weight form D(0.25) / D(0.5); no decision role)", ""]
    for nm, rl, drop in (("owner-verdict overlay" + ("" if overlay else " (none on this set)"), overlay, set()),
                         ("P-SAT / R-SAT pairs excluded", {}, sat_t)):
        R2 = [dict(r, type=rl[r["t"]]) if r["t"] in rl else r for r in R if r["t"] not in drop]
        o = scores(R2, cells, stems, "baseline", "candidate1")["weight"]
        L.append(f"- {nm} ({len(R) - len(R2)} pairs dropped, {sum(r['t'] in rl for r in R)} relabelled): D(0.25) {fD(o['D0.25'])}; D(0.5) {fD(o['D0.5'])}")
    L += ["", "## (b) Gated secondary: C1 + H35 vs candidate 1 (non-inferiority, weight form)", "",
          f"H35 illumination mask ⊇ candidate 1's on every image: {'yes' if all(superset.values()) else 'NO: ' + ', '.join(s for s, v in superset.items() if not v)}.", ""]
    if heldout and not a_pass:
        L.append("Gate closed: (a) did not adopt candidate 1, so (b) is not tested (protocol §4).")
        b_out = "not tested (gate closed)"
    else:
        S = scores(R, cells, stems, "candidate1", "c1_h35")
        ws = S["weight"]
        changed = [t for t in cells["candidate1"] if any(cells["candidate1"][t][f] != cells["c1_h35"][t][f] for f in FIELDS)]
        b_out = h35_outcome(ws)
        npx = sum(pxdiff.values())
        L += [f"**Outcome: H35 {b_out}.** Upper CI of Δ weight conf_long {ws['dconf'][2]:+.4f} (margin +{NI_MARGIN}); "
              f"point Δ weight recall {ws['drec'][0]:+.4f}.",
              f"Changes vs candidate 1: {npx} illumination pixels on {sum(v > 0 for v in pxdiff.values())} images "
              f"({', '.join(f'{s} {v}' for s, v in pxdiff.items() if v) or 'none'}); {len(changed)} pairs changed in any field "
              "(centre hit, centre hit on long contours, weight relaxed, weight relaxed on long contours)."
              + ("" if heldout else " Dry run: the gate is evaluated regardless of (a)."), "",
              "| form | Δrecall [CI] | Δconf_long [CI] | D(0.25) [CI]; LOO | D(0.5) [CI]; LOO |", "|---|---|---|---|---|"]
        for form in ("weight", "centre"):
            o = S[form]
            L.append(f"| {form} | {f3(o['drec'])} | {f3(o['dconf'])} | {fD(o['D0.25'])} | {fD(o['D0.5'])} |")
    # no decision role: absolute figures and harm
    M_ = [r for r in R if r["type"] == "m"]
    wm = sum(r["w4"] for r in M_)
    hw = lambda v, f: sum(r["w4"] for r in M_ if cells[v][r["t"]].get(f)) / max(wm, 1e-12)
    L += ["", "## Absolute figures per variant (no decision role)", "",
          "| variant | recall: weight / centre | conf_long: weight / centre | harm now: zone / strict / weight | harm, Laplacian restricted: zone / strict / weight |",
          "|---|---|---|---|---|"]
    for v in VARS:
        rw = ratio_arrays(R, cells, stems, v, "rec", "wrel")
        rc = ratio_arrays(R, cells, stems, v, "rec", "hit")
        cw = ratio_arrays(R, cells, stems, v, "conf", "wrel_long")
        cc = ratio_arrays(R, cells, stems, v, "conf", "hit_long")
        r_ = lambda a: a[:, 0].sum() / max(a[:, 1].sum(), 1e-12)
        L.append(f"| {v} | {r_(rw):.3f} / {r_(rc):.3f} | {r_(cw):.3f} / {r_(cc):.3f} | {hw(v, 'zone'):.3f} / {hw(v, 'strict'):.3f} / {hw(v, 'weight'):.3f} | "
                 f"{hw(v, 'zone_nl'):.3f} / {hw(v, 'strict_nl'):.3f} / {hw(v, 'weight_nl'):.3f} |")
    L += ["", "## Per image (weight form: recall / conf_long)", "", "| image | i+b | m | baseline | candidate 1 | C1 + H35 |", "|---|---|---|---|---|---|"]
    for s in stems:
        X = [r for r in R if r["image"] == s]
        ib, m = [r for r in X if r["type"] != "m"], [r for r in X if r["type"] == "m"]
        ws_ = lambda Y, v, f: sum(r["w4"] for r in Y if cells[v][r["t"]][f]) / max(sum(r["w4"] for r in Y), 1e-12)
        L.append(f"| {s} | {len(ib)} | {len(m)} | " + " | ".join(f"{ws_(ib, v, 'wrel'):.3f} / {ws_(m, v, 'wrel_long'):.3f}" for v in VARS) + " |")
    return L, dict(primary=grade, gated_h35=b_out)


def execute(setname, out, workers, heldout):
    cfg = config(setname)
    if sha(cfg["desc"]) != sha(cfg["desc_mirror"]):
        raise SystemExit(f"{cfg['desc']} and {cfg['desc_mirror']} differ: refusing")
    det = out / "det"
    groups = {}
    for s in cfg["stems"]:
        groups.setdefault((str(Path(cfg["img"][s]).parent), str(Path(cfg["isd"][s]).parent)), []).append(s)
    for (idir, sdir), ss in groups.items():
        subprocess.run([sys.executable, str(HERE / "candidates_v2.py"), "run", "--stems", *ss, "--img-dir", idir, "--isd-dir", sdir,
                        "--raw-dir", str(cfg["raw"]), "--geom-dir", str(cfg["geom"]), "--out", str(det), "--workers", str(workers)], check=True)
    D = json.loads(Path(cfg["desc"]).read_text())["recs"]
    recs = {str(r["t"]): r for r in D}
    tq = {str(q["t"]) for q in cfg["pairs"]}
    if tq != set(recs):
        raise SystemExit(f"descriptor pairs differ from the snapshot: {len(tq ^ set(recs))} pairs")
    jobs = [(s, det, cfg["inputs"][s]["geom"], [q for q in cfg["pairs"] if q["image"] == s], recs) for s in cfg["stems"]]
    with ProcessPoolExecutor(workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        res = list(ex.map(_cells_one, jobs))
    cells = {v: {t: c for _, o, _ in res for t, c in o[v].items()} for v in VARS}
    superset = {s: sup[0] for s, _, sup in res}
    pxdiff = {s: sup[1] for s, _, sup in res}
    R = [dict(t=str(r["t"]), image=r["image"], type=r["type"], w4=float(r["w4"])) for r in D]
    sat_t = {str(r["t"]) for r in D if r.get("class") in ("P-SAT", "R-SAT")}
    log = dict(at=dt.datetime.now().isoformat(timespec="seconds"), set=setname, stems=cfg["stems"],
               protocol_sha256=sha(PROTOCOL) if PROTOCOL.exists() else None, scorer_sha256=sha(__file__),
               desc_sha256=sha(cfg["desc"]), pairs_sha256=sha(cfg["pairs_file"]),
               inputs_sha256=sha(INPUTS) if heldout else None,
               manifests={v: sha(HERE / "frozen" / v / "MANIFEST.json") for v in ("candidate1", "c1_h35")})
    L, outcome = report(setname, cfg["stems"], R, cells, cfg["overlay"], sat_t, log, heldout, superset, pxdiff)
    log["outcome"] = outcome
    (out / "report.md").write_text("\n".join(L) + "\n")
    (out / "cells.json").write_text(json.dumps(dict(cells=cells, R=R, stems=cfg["stems"])))
    (out / "log.json").write_text(json.dumps(log, indent=1))
    print("\n".join(L))


def cmd_dryrun(a):
    out = VOUT / "dev_dryrun"
    out.mkdir(parents=True, exist_ok=True)
    execute("dev", out, a.workers, heldout=False)


def cmd_power(a):
    """Dev only: resample the 10 dev images to 15 (2000 draws, seed 0); per draw, the protocol's own image bootstrap
    (2000 draws of the 15, seed 0) gives the CI lower bounds of candidate 1's weight D(0.25) and D(0.5)."""
    z = json.loads((VOUT / "dev_dryrun" / "cells.json").read_text())
    cells, R, stems = z["cells"], z["R"], z["stems"]
    A = {v: (ratio_arrays(R, cells, stems, v, "rec", "wrel"), ratio_arrays(R, cells, stems, v, "conf", "wrel_long")) for v in ("baseline", "candidate1")}
    outer = np.random.default_rng(0).integers(0, len(stems), (2000, 15))
    inner = np.random.default_rng(0).integers(0, 15, (NBOOT, 15))
    res = {lam: [] for lam in LAMS}
    for o in outer:
        sel = o[inner]                                         # (NBOOT, 15) dev-image indices
        r_ = lambda a: a[sel, 0].sum(1) / np.maximum(a[sel, 1].sum(1), 1e-12)
        dr = r_(A["candidate1"][0]) - r_(A["baseline"][0])
        dc = r_(A["candidate1"][1]) - r_(A["baseline"][1])
        for lam in LAMS:
            res[lam].append(np.percentile(dr - lam * dc, 2.5))
    out = {str(lam): dict(share_lower_gt0=float(np.mean(np.array(v) > 0)), median_lower=float(np.median(v))) for lam, v in res.items()}
    (VOUT / "dev_power.json").write_text(json.dumps(out, indent=1))
    for lam, v in out.items():
        print(f"D({lam}): share of 15-image resamples with CI lower bound > 0 = {v['share_lower_gt0']:.3f} (median lower bound {v['median_lower']:+.4f})")


def cmd_pin(a):
    cfg = config("heldout")
    pins = {s: {k: dict(path=str(p), sha256=sha(p)) for k, p in d.items()} for s, d in cfg["inputs"].items()}
    INPUTS.write_text(json.dumps(dict(pinned_at=dt.datetime.now().isoformat(timespec="seconds"), note="SHA-256 only; "
                                      "files hashed, not opened as images", inputs=pins), indent=1))
    print(f"{INPUTS}: {sum(len(d) for d in pins.values())} files; SHA-256 {sha(INPUTS)}")


def cmd_score(a):
    text = PROTOCOL.read_text() if PROTOCOL.exists() else ""
    if not any(l.startswith("Status: APPROVED") for l in text.splitlines()[:12]):
        raise SystemExit("VALIDATION_PROTOCOL.md is not approved: refusing to touch the held-out images")
    cfg = config("heldout")
    need = {"scorer": sha(__file__), "input manifest": sha(INPUTS), "pairs CSV": sha(cfg["pairs_file"]),
            "held-out descriptors": sha(cfg["desc"]),
            **{f"manifest {v}": sha(HERE / "frozen" / v / "MANIFEST.json") for v in ("candidate1", "c1_h35")}}
    miss = [k for k, h in need.items() if h not in text]
    if miss:
        raise SystemExit(f"the approved protocol does not quote the current SHA-256 of: {miss}")
    if sha(cfg["desc"]) != sha(cfg["desc_mirror"]):
        raise SystemExit("the two desc_heldout.json copies differ: refusing")
    pins = json.loads(INPUTS.read_text())["inputs"]
    bad = [f"{s}:{k}" for s, d in cfg["inputs"].items() for k, p in d.items()
           if not Path(p).exists() or pins.get(s, {}).get(k, {}).get("sha256") != sha(p)]
    if bad or set(pins) != set(cfg["stems"]):
        raise SystemExit(f"inputs differ from the pinned manifest: {bad[:6]}")
    out = VOUT / "heldout"
    if out.exists():
        raise SystemExit(f"{out} exists: the held-out validation runs once only")
    out.mkdir(parents=True)
    execute("heldout", out, a.workers, heldout=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("dryrun", "score"):
        sub.add_parser(n).add_argument("--workers", type=int, default=6)
    sub.add_parser("power")
    sub.add_parser("pin")
    a = ap.parse_args()
    cv2.setNumThreads(1)
    {"dryrun": cmd_dryrun, "score": cmd_score, "power": cmd_power, "pin": cmd_pin}[a.cmd](a)


if __name__ == "__main__":
    main()
