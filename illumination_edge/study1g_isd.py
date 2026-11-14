#!/usr/bin/env python3
"""Study 1g (side check; no new model): the existing ViT ISD at full resolution vs the resize-to-512 maps, on the 25
development images (dev v2 + the 15; reported separately and pooled).

    illumination_edge/run.sh study1g_isd.py maps     [--device cuda]   # ViT maps -> outputs/study1g/isd_{full,r512}/
    illumination_edge/run.sh study1g_isd.py compute  [--workers 6]     # Study 1b / 1c features with each map
    illumination_edge/run.sh study1g_isd.py report                     # -> walkthrough/study1g/report.md

Maps: log_chromaticity/make_isd_and_logchroma.py (run unmodified in its own uv project; outputs only under
outputs/study1g/): `--full-res` (ViT ver3 at native size; the script pads to /16 and interpolates the positional
embedding) and the default resize-to-512-and-back. The regenerated 512 maps are checked against the maps the project
uses (dev: log_chromaticity/data/batch1/output; the 15: outputs/heldout/isd); the "512" arm is the project's maps.
Detections are held fixed (frozen masks, as used everywhere): only the ISD map given to the feature code changes, so
the comparison isolates the ISD. Features: study1b_cues._one (pair p, z with the constant 1.8 deg ISD error) and
study1c._one (contour features -> study1d.calibrate: per-image bias, q68 and sigma_ISD with own noise removed, over
extended-continuation step - material contours). z with the per-image sigma_ISD: study1e.py auc's formula, each map
with its own calibration. AUC: i vs P-COLOURBLIND m (sat_touch excluded), image bootstrap 2000 draws seed 0.
"""

import argparse
import json
import multiprocessing
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import common as C
import study1b_cues as S1
import study1c as S1C
import study1d as S1D
import walkthrough as W

HERE = Path(__file__).resolve().parent
OUT = C.OUT / "study1g"
DOC = HERE / "walkthrough" / "study1g"
MAPS = {"full": OUT / "isd_full", "r512": OUT / "isd_r512"}


def configs():
    return {s: W.set_config(s) for s in ("dev", "heldout")}


def cmd_maps(a):
    cf = configs()
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for arm, d in MAPS.items():
        d.mkdir(parents=True, exist_ok=True)
        for s, cfg in cf.items():
            for st in cfg["stems"]:
                if (d / f"{st}_isd.tiff").exists():
                    continue
                cmd = ["uv", "run", "--project", str(C.LOGCHROMA), "python", str(C.LOGCHROMA / "make_isd_and_logchroma.py"),
                       str(cfg["img"][st]), str(d), "--no-preview", "--device", a.device] + (["--full-res"] if arm == "full" else [])
                subprocess.run(cmd, check=True, env=env, cwd=str(C.LOGCHROMA), capture_output=True)
                print(arm, st, flush=True)
    # reproducibility of the project's 512 maps, and the full-res vs 512 angle per image
    rows = []
    for s, cfg in cf.items():
        for st in cfg["stems"]:
            proj = C.unit(cv2.imread(str(cfg["isd"][st]), cv2.IMREAD_UNCHANGED).astype(np.float64))
            r5 = C.unit(cv2.imread(str(MAPS["r512"] / f"{st}_isd.tiff"), cv2.IMREAD_UNCHANGED).astype(np.float64))
            fu = C.unit(cv2.imread(str(MAPS["full"] / f"{st}_isd.tiff"), cv2.IMREAD_UNCHANGED).astype(np.float64))
            ang = lambda x, y: np.degrees(np.arccos(np.clip((x * y).sum(-1), -1, 1)))
            a1, a2 = ang(proj, r5), ang(proj, fu)
            rows.append(dict(set=s, stem=st, shape=list(proj.shape[:2]), regen512_max=float(a1.max()), regen512_med=float(np.median(a1)),
                             full_vs_512_med=float(np.median(a2)), full_vs_512_p90=float(np.percentile(a2, 90))))
    (OUT / "maps.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(r)


def _b(job):
    return S1._one(job)


def _c(job):
    return S1C._one(job)


def cmd_compute(a):
    cf = configs()
    c1b = json.loads((C.OUT / "study1b" / "cues.json").read_text())
    for arm in ("full", "r512_project"):
        jb, jc = [], []
        for s, cfg in cf.items():
            cfg = dict(cfg)
            if arm == "full":
                cfg["isd"] = {st: MAPS["full"] / f"{st}_isd.tiff" for st in cfg["stems"]}
            D = json.loads(S1.DESC[s].read_text())["recs"]
            jb += [(s, st, cfg, [r for r in D if r["image"] == st]) for st in cfg["stems"]]
            jc += [(s, st, cfg, [r for r in D if r["image"] == st], c1b) for st in cfg["stems"]]
        # spawned workers (owner, 2026-11-13): the forked pool deadlocked at start-up
        with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn"), initializer=cv2.setNumThreads, initargs=(1,)) as ex:
            rb, rc = [], []
            for r in ex.map(_b, jb):
                rb.append(r)
                print(arm, "1b", len(rb), "/", len(jb), flush=True)
            for r in ex.map(_c, jc):
                rc.append(r)
                print(arm, "1c", len(rc), "/", len(jc), flush=True)
        E = [e for _, _, o, _, _ in rb for e in o]
        Z = {f"{s}|{st}": d for s, st, d in rc}
        (OUT / f"cues_{arm}.json").write_text(json.dumps(dict(pairs=E), default=float))
        (OUT / f"data_{arm}.json").write_text(json.dumps(Z, default=float))
        print(arm, len(E), "pairs", len(Z), "images", flush=True)


def z2(E, cal):
    for e in E:
        th = np.radians(e["angle_neutral"]) if e.get("angle_neutral") is not None else 0
        if e["p"] is None or th <= 0:
            e["z2"] = None
            continue
        nv = max(e["sigma_p"] ** 2 - (np.radians(1.8) ** 2) / (2 * th ** 2), 0)
        e["z2"] = (e["p"] - 0.5) / np.sqrt(nv + (cal[f"{e['set']}|{e['image']}"]["sigma"] / th) ** 2)
    return E


def cmd_report(a):
    DOC.mkdir(parents=True, exist_ok=True)
    M = {r["stem"]: r for r in json.loads((OUT / "maps.json").read_text())}
    res = {}
    for arm in ("r512_project", "full"):
        Z = json.loads((OUT / f"data_{arm}.json").read_text())
        cal, pooled = S1D.calibrate(Z)
        E = z2(json.loads((OUT / f"cues_{arm}.json").read_text())["pairs"], cal)
        res[arm] = (cal, pooled, E)
    # sanity: the project-map recompute reproduces the stored study1b cues
    E0 = {e["t"]: e for e in json.loads((C.OUT / "study1b" / "cues.json").read_text())["pairs"]}
    mism = sum(1 for e in res["r512_project"][2] if e["t"] in E0 and not (
        (e["z"] is None and E0[e["t"]]["z"] is None) or (e["z"] is not None and E0[e["t"]]["z"] is not None and abs(e["z"] - E0[e["t"]]["z"]) < 1e-9)))
    deg = np.degrees
    L = ["# Study 1g: ViT ISD at full resolution vs resize-to-512 (25 development images; side check, descriptive)", "",
         "Method: `study1g_isd.py` docstring. Detections fixed; only the ISD map changes. "
         f"Check: the project-map recompute reproduces the stored Study 1b z on all pairs (mismatches {mism}).", "",
         "## Per-image calibrated ISD scatter (study1d.calibrate; extended-continuation step − material contours)", "",
         "| image | set | size | regenerated 512 vs project map: max angle (°) | full vs 512: median / p90 angle (°) | "
         "512: contours, bias θ1, q68, σ_ISD (°) | full: contours, bias θ1, q68, σ_ISD (°) |", "|---|---|---|---|---|---|---|"]
    keys = sorted(res["full"][0])
    for k in keys:
        s, st = k.split("|")
        m = M[st]
        cells = []
        for arm in ("r512_project", "full"):
            c = res[arm][0][k]
            cells.append(f"{c['n']}{'' if c['src'] == 'image' else ' (pooled)'}, {deg(c['b1']):+.2f}, {deg(c['q68']):.2f}, {deg(c['sigma']):.2f}")
        L.append(f"| {st} | {'dev' if s == 'dev' else '15'} | {m['shape'][1]}×{m['shape'][0]} | {m['regen512_max']:.3f} | "
                 f"{m['full_vs_512_med']:.2f} / {m['full_vs_512_p90']:.2f} | " + " | ".join(cells) + " |")
    for arm in ("r512_project", "full"):
        p = res[arm][1]
        sig = [deg(res[arm][0][k]["sigma"]) for k in keys if res[arm][0][k]["src"] == "image"]
        L.append("")
        L.append(f"**{arm}:** pooled bias θ1 {deg(p['b1']):+.2f}°, q68 {deg(p['q68']):.2f}°, σ_ISD {deg(p['sigma']):.2f}°; "
                 f"per-image σ_ISD median {np.median(sig):.2f}° (range {min(sig):.2f}–{max(sig):.2f}°, {len(sig)} images calibrated on their own contours).")
    L += ["", "## z AUC, i vs P-COLOURBLIND m (sat_touch excluded; image-bootstrap 95 % CI; n+ / n−)", "",
          "| map | cue | " + " | ".join(f"{sc}: with WEAK" for sc, _ in S1.SCOPES) + " | pooled: without WEAK |", "|---|---|---|---|---|---|"]
    for arm, nm in (("r512_project", "resize-512 (project)"), ("full", "full resolution")):
        E = res[arm][2]
        for cn, f in (("z (Study 1b, constant 1.8°)", lambda e: e["z"]), ("z with per-image σ_ISD", lambda e: e["z2"]), ("p", lambda e: e["p"])):
            cells = [S1.fmt(S1.boot([e for e in E if sf(e)], f, S1.IS_CB, S1.IS_I)) for _, sf in S1.SCOPES]
            cells.append(S1.fmt(S1.boot(E, f, S1.IS_CBS, S1.IS_I)))
            L.append(f"| {nm} | {cn} | " + " | ".join(cells) + " |")
    # paired difference of AUC (full - 512), same bootstrap draws
    L += ["", "Paired AUC difference (full − 512), pooled with WEAK, same image draws (2000, seed 0):", ""]
    E5 = {e["t"]: e for e in res["r512_project"][2]}
    EF = {e["t"]: e for e in res["full"][2]}
    ims = sorted({e["image"] for e in E5.values()})
    for cn, fk in (("z (1.8°)", "z"), ("z (per-image σ)", "z2")):
        # pairs usable under both maps, grouped by image (vectorised bootstrap; duplicates kept as in S1.boot)
        T = [t for t in E5 if t in EF and E5[t][fk] is not None and EF[t][fk] is not None and (S1.IS_CB(E5[t]) or S1.IS_I(E5[t]))]
        lab = np.array([S1.IS_CB(E5[t]) for t in T])
        v5, vF = np.array([E5[t][fk] for t in T], float), np.array([EF[t][fk] for t in T], float)
        gi = {i: np.array([n for n, t in enumerate(T) if E5[t]["image"] == i]) for i in ims}
        def dauc(idx):
            return S1.auc(vF[idx][lab[idx]], vF[idx][~lab[idx]]) - S1.auc(v5[idx][lab[idx]], v5[idx][~lab[idx]])
        pt = dauc(np.arange(len(T)))
        rng = np.random.default_rng(0)
        ds = [dauc(np.concatenate([gi[i] for i in rng.choice(ims, len(ims))])) for _ in range(2000)]
        lo, hi = np.nanpercentile(ds, [2.5, 97.5])
        L.append(f"- {cn}: {pt:+.3f} [{lo:+.3f}, {hi:+.3f}] ({int(lab.sum())} / {int((~lab).sum())} pairs defined under both maps)")
    rd = DOC / "report.reading.md"
    if rd.exists():
        L += ["", rd.read_text().rstrip()]
    (DOC / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["maps", "compute", "report"])
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu", "auto"])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    {"maps": cmd_maps, "compute": cmd_compute, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
