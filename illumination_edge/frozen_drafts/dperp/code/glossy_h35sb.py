#!/usr/bin/env python3
"""Frozen H35-SB (surface bound) on step - material (frozen/sm_h35sb) and on H29 (frozen/h29_h35sb). Runner, dev
verification and freeze (owner, 2026-11-15: H35-SB selected on the glossy dev subset under the pre-declared rule; candidate
for the glossy test only, not adopted).

    illumination_edge/run.sh glossy_h35sb.py verify [--workers 6]     # glossy dev (12): reproduces glossy_h35var's H35-SB cells exactly
    illumination_edge/run.sh glossy_h35sb.py freeze                   # once: frozen/sm_h35sb/, frozen/h29_h35sb/ (needs a passing verify)
    illumination_edge/run.sh glossy_h35sb.py run --stems S1 ... --img-dir I --isd-dir D --raw-dir R --geom-dir G --out O

H35-SB = H35 with its darkest-pixel bound replaced by a surface bound; everything else as H35 (walkthrough_h35):
  candidates  base material pixels within 2 px of a raw step pixel; material_edges' fine half-disk statistics
              (major_edges.me_stats); surfaces = geom region (make_benchmark.geom_regions of geom_v1_1 w) x lit-side
              in-plane chroma cluster (radius 0.05)
  S           one neutral S per surface, argmin over a 40-value grid of mean(min(D_i(S), 8)) over the surface's pixels
  bound (SB)  S <= the 5th percentile, over the surface's candidate pixels, of 0.95 min(A, B) (smallest channel)
  release     S > 0, D(S) < 2 and the direction cosine >= 0.5; released pixels leave the material edges; pieces < 10 px
              dropped
  illum       raw step & ~(distance to the released material <= 2); w_illum: soft map plateau 2 / sigma 1 (w_min 0.05)
Bases: sm = frozen step - material (material_edges at its defaults); h29 = candidate 1's material edges
(candidates_v2.material_h29: coarse check skipped where fine strength >= 8). Outputs per image: <out>/<arm>/<stem>.npz
with illum, material, w_illum for arms sm, sm_h35sb, h29, h29_h35sb. `run` refuses if any file in frozen/{sm_h35sb,h29_h35sb}/
MANIFEST.json changed.
"""

import argparse
import datetime as dt
import hashlib
import json
import multiprocessing
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import common as C

HERE = Path(__file__).resolve().parent
FROZEN = HERE / "frozen"
NAMES = {"sm_h35sb": "step - material + H35-SB (surface bound)", "h29_h35sb": "H29 + H35-SB (surface bound)"}
PARAMS = dict(bound="surface: 5th percentile over the surface's candidate pixels of 0.95 min(A, B), smallest channel", bound_pct=5.0,
              shared_s=True, neutral=True, tau=2.0, cos=0.5, chroma_r=0.05, n_grid=40, clip=8.0, candidates_px=2.0, min_len=10,
              remove_px=2.0, soft=dict(r0=2.0, sigma=1.0, w_min=0.05), regions="make_benchmark.geom_regions(geom_v1_1 w, 0.005)",
              selected="glossy dev subset, pre-declared rule (DECISIONS.md 2026-11-15); candidate for the glossy test only")
CODE = ["illumination_edge/glossy_h35sb.py", "illumination_edge/walkthrough_h35.py", "illumination_edge/candidates_v2.py",
        "illumination_edge/major_edges.py", "illumination_edge/make_benchmark.py", "illumination_edge/common.py",
        "log_chromaticity/material_edges.py"]
VERIFY = C.OUT / "frozen_verify" / "glossy_h35sb_dev.json"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def release_sb(P, surf):
    import walkthrough_h35 as WH
    rel = np.zeros(len(surf), bool)
    for s_ in np.unique(surf):
        idx = np.flatnonzero(surf == s_)
        smax = np.percentile(P["pmax"][idx].min(1), PARAMS["bound_pct"])
        Sk = np.maximum(smax, 0) * np.arange(WH.NS) / WH.NS
        Sv = np.broadcast_to(np.repeat(Sk[:, None], 3, 1)[None], (len(idx), WH.NS, 3))
        D = WH.D_of(P, idx, Sv)
        k = int(np.argmin(np.minimum(D, WH.CLIP).mean(0)))
        Svec, Dk = np.full(3, Sk[k]), D[:, k]
        ok = (Svec.max() > 0) & (Dk < WH.TAU)
        if Svec.max() > 0:
            ok &= WH._cos_rows(P, idx, np.broadcast_to(Svec, (len(idx), 3))) >= WH.COS
        rel[idx] = ok
    return rel


def sb_material(img, isd, raw, material, regions):
    import major_edges as MJ
    import walkthrough_h35 as WH
    cand = material & (C.dist_to(raw) <= PARAMS["candidates_px"])
    rr, cc, rec = MJ.me_stats(img, isd, cand)
    P = WH.prep(rec)
    surf, _ = WH.surfaces(P, regions, rr, cc)
    return WH.released_material(material, rr, cc, release_sb(P, surf))


def run_image(img, isd, raw, gw):
    import candidates_v2 as CV
    import make_benchmark as MB
    mat29, mat0 = CV.material_h29(img, isd)
    regions = MB.geom_regions(gw)
    sp = PARAMS["soft"]
    out = {}
    for bn, m in (("sm", mat0), ("h29", mat29)):
        il = raw & ~(C.dist_to(m) <= PARAMS["remove_px"])
        out[bn] = (il, m, CV.w_illum(il, sp["r0"], sp["sigma"], sp["w_min"]))
        m1 = sb_material(img, isd, raw, m, regions)
        il1 = raw & ~(C.dist_to(m1) <= PARAMS["remove_px"])
        out[f"{bn}_h35sb"] = (il1, m1, CV.w_illum(il1, sp["r0"], sp["sigma"], sp["w_min"]))
    return out


def check_frozen():
    for v in NAMES:
        m = json.loads((FROZEN / v / "MANIFEST.json").read_text())
        bad = [p for p, h in m["code"].items() if sha(C.CODEBASE / p) != h]
        if sha(FROZEN / v / "params.json") != m["params_sha256"]:
            bad.append(f"frozen/{v}/params.json")
        if bad:
            raise SystemExit(f"{v}: frozen files changed: {bad}")


def _run_one(job):
    cv2.setNumThreads(1)
    stem, img_p, isd_p, raw_p, geom_p, out = job
    img = C.load_rgb(img_p)
    isd = cv2.imread(str(isd_p), cv2.IMREAD_UNCHANGED)
    raw = np.load(raw_p)["illum"].astype(bool)
    gw = np.load(geom_p)["w"].astype(np.float32)
    res = run_image(img, isd, raw, gw)
    for v, (il, mat, wi) in res.items():
        (Path(out) / v).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(Path(out) / v / f"{stem}.npz", illum=il, material=mat, w_illum=wi)
    return stem


def cmd_run(a):
    check_frozen()
    jobs = [(s, Path(a.img_dir) / f"{s}.tif", Path(a.isd_dir) / f"{s}_isd.tiff", Path(a.raw_dir) / f"{s}.npz", Path(a.geom_dir) / f"{s}.npz", a.out)
            for s in a.stems]
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        for s in ex.map(_run_one, jobs):
            print(s, flush=True)
    log = dict(at=dt.datetime.now().isoformat(timespec="seconds"), stems=a.stems, out=str(a.out),
               manifests={v: sha(FROZEN / v / "MANIFEST.json") for v in NAMES})
    (Path(a.out) / "run_log.json").write_text(json.dumps(log, indent=1))


# ---------------------------------------------------------------- verify on the glossy dev subset
def _verify_one(stem):
    cv2.setNumThreads(1)
    import armb2 as AB
    import walkthrough as W
    cfg = W.set_config("glossy")
    img = C.load_rgb(cfg["img"][stem])
    isd = cv2.imread(str(cfg["isd"][stem]), cv2.IMREAD_UNCHANGED)
    raw = np.load(Path(cfg["raw"]) / f"{stem}.npz")["illum"].astype(bool)
    gw = np.load(Path(cfg["geom"]) / f"{stem}.npz")["w"].astype(np.float32)
    det = np.load(Path(cfg["det"]) / f"{stem}.npz")
    res = run_image(img, isd, raw, gw)
    desc = {r["t"]: r for r in json.loads((W.OUT / "desc_glossy.json").read_text())["recs"] if r["image"] == stem}
    pairs = {str(q["t"]): q for q in cfg["pairs"] if str(q["t"]) in desc}
    cells = {v: AB.cells_of(res[v][0], desc, pairs, gw)[0] for v in res}
    return stem, cells, bool(np.array_equal(res["sm"][0], det["illum"].astype(bool))), bool(np.array_equal(res["sm"][1], det["material"].astype(bool)))


def cmd_verify(a):
    import glossy_eval as GE
    import walkthrough as W
    GE.verify_frozen()
    X = json.loads((C.OUT / "glossy_h35var" / "data.json").read_text())["cells"]
    E = json.loads((GE.OUT / "data.json").read_text())["cells"]
    ref = {"sm": E["SM"], "h29": E["H29"], "sm_h35sb": X["SM + H35-SB surface bound"], "h29_h35sb": X["H29 + H35-SB surface bound"]}
    mism, base_ok = {v: 0 for v in ref}, []
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        for stem, cells, il_ok, mat_ok in ex.map(_verify_one, W.set_config("glossy")["stems"]):
            base_ok.append((stem, il_ok, mat_ok))
            for v, c in cells.items():
                mism[v] += sum(c[t] != ref[v][t] for t in c)
            print(stem, "sm illum / material equal the frozen detector:", il_ok, mat_ok, flush=True)
    ok = all(m == 0 for m in mism.values()) and all(x and y for _, x, y in base_ok)
    VERIFY.parent.mkdir(parents=True, exist_ok=True)
    VERIFY.write_text(json.dumps(dict(at=dt.datetime.now().isoformat(timespec="seconds"), ok=ok, cell_mismatches=mism,
                                      base_equal_frozen_detector=base_ok, code={p: sha(C.CODEBASE / p) for p in CODE}), indent=1))
    print("verify:", "ok" if ok else "FAILED", mism)
    if not ok:
        raise SystemExit(1)


def cmd_freeze(a):
    v = json.loads(VERIFY.read_text())
    if not v["ok"]:
        raise SystemExit("verify did not pass")
    stale = [p for p, h in v["code"].items() if sha(C.CODEBASE / p) != h]
    if stale:
        raise SystemExit(f"code changed since verify: {stale}")
    for name, desc in NAMES.items():
        d = FROZEN / name
        if (d / "MANIFEST.json").exists():
            raise SystemExit(f"{d} is frozen already")
        (d / "code").mkdir(parents=True, exist_ok=True)
        params = dict(PARAMS, arm=name, base="step - material (frozen material edges)" if name == "sm_h35sb" else "H29 (candidate 1 material edges)")
        (d / "params.json").write_text(json.dumps(params, indent=1) + "\n")
        for p in CODE:
            shutil.copyfile(C.CODEBASE / p, d / "code" / Path(p).name)
        M = dict(frozen_at=dt.datetime.now().isoformat(timespec="seconds"), name=name, description=desc, params="params.json",
                 params_sha256=sha(d / "params.json"), code={p: sha(C.CODEBASE / p) for p in CODE},
                 code_copies={Path(p).name: sha(d / "code" / Path(p).name) for p in CODE},
                 code_copies_note="unchanged copies of the files in `code` at freeze; the runner checks the originals' SHA-256",
                 depends_on={"frozen/MANIFEST.json": sha(FROZEN / "MANIFEST.json"), "frozen/candidate1/MANIFEST.json": sha(FROZEN / "candidate1" / "MANIFEST.json")},
                 dev_verify=str(VERIFY), dev_verify_sha256=sha(VERIFY), approved="owner instruction 2026-11-15 (chat): freeze H35-SB on step - material and on H29")
        (d / "MANIFEST.json").write_text(json.dumps(M, indent=1) + "\n")
        (d / "README.md").write_text(f"# {name} (FROZEN {M['frozen_at']})\n\n{desc}. Runner: `glossy_h35sb.py run` (refuses if any file in "
                                     "MANIFEST.json changed); definition in the runner's docstring; code copies in `code/`. Candidate for the "
                                     "glossy test only, not adopted (DECISIONS.md 2026-11-15). Read-only.\n")
        for f in [d / "params.json", d / "MANIFEST.json", d / "README.md"] + list((d / "code").iterdir()):
            os.chmod(f, 0o444)
        print("frozen", d, M["params_sha256"][:12])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    vv = sub.add_parser("verify")
    vv.add_argument("--workers", type=int, default=6)
    sub.add_parser("freeze")
    r = sub.add_parser("run")
    r.add_argument("--stems", nargs="+", required=True)
    for k in ("img-dir", "isd-dir", "raw-dir", "geom-dir", "out"):
        r.add_argument(f"--{k}", required=True)
    r.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    {"verify": cmd_verify, "freeze": cmd_freeze, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
