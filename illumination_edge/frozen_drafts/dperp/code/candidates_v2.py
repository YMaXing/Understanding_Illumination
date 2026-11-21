#!/usr/bin/env python3
"""Frozen Step-3 candidates (2026-11-11): candidate 1 and C1 + H35. Runner, dev verification and freeze.

    illumination_edge/run.sh candidates_v2.py verify [--workers 6]          # dev only: bit-identical to the Step-3 code
    illumination_edge/run.sh candidates_v2.py freeze                        # frozen/candidate1, frozen/c1_h35 (once)
    illumination_edge/run.sh candidates_v2.py run --stems S1 S2 ... --img-dir I --isd-dir D --raw-dir R --geom-dir G --out O

candidate 1 = step - material with H29 material edges + soft map plateau 1 / sigma 1:
  material  material_edges at its defaults (read-only module), except that the coarse check is skipped where the fine
            strength is >= 2 hi = 8: fine NMS candidates (> lo) kept where (coarse support) OR (fine strength, rounded to
            float16 as cached in Step 3, >= 8); pieces >= 10 px (8-connected). Everything else as the detector.
  illum     raw step & ~(distance to material <= 2)          (raw step = the frozen step_raw detections)
  w_illum   1 - 0.95 soft, soft = exp(-max(d - 1, 0)^2 / 2) for d <= 4 (d = distance to illum), else 0
C1 + H35 = candidate 1 with H35 (all constraints) releasing material pixels before the subtraction (walkthrough_h35:
  surface-shared neutral S per geom region x lit-side chroma cluster (0.05), S <= the region's darkest valid 5x5 mean
  pixel, release when S > 0, D(S) < 2 and the direction cosine >= 0.5; then pieces < 10 px dropped).
Baseline (for the scorer) = frozen step - material with the frozen soft map (r0 2, sigma 1; candidates.py OUTPUT).
Outputs per image and variant: <out>/<variant>/<stem>.npz with illum (bool), material (bool), w_illum (float32).
`run` refuses to start if any frozen code or parameter file changed (frozen/<variant>/MANIFEST.json).
"""

import argparse
import datetime as dt
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

import common as C

HERE = Path(__file__).resolve().parent
FROZEN = HERE / "frozen"
VARIANTS = ("candidate1", "c1_h35")
PARAMS = dict(lo=2.0, hi=4.0, h29_fine_skip=8.0, h29_float16=True, min_len=10, remove_px=2.0,
              soft=dict(r0=1.0, sigma=1.0, w_min=0.05),
              h35=dict(config="all constraints", tau=2.0, cos=0.5, chroma_r=0.05, n_grid=40, clip=8.0,
                       bound="geom region darkest valid 5x5 mean, min over channels", candidates="material px within 2 px of raw step"))
BASELINE_SOFT = dict(r0=2.0, sigma=1.0, w_min=0.05)
CODE = ["illumination_edge/candidates_v2.py", "illumination_edge/walkthrough_h35.py", "illumination_edge/major_edges.py",
        "illumination_edge/make_benchmark.py", "illumination_edge/common.py", "log_chromaticity/material_edges.py"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def w_illum(illum, r0, sigma, w_min=0.05):
    """As candidates.soft_map (illumination term only) at the given plateau / fall-off."""
    if not illum.any():
        return np.ones(illum.shape, np.float32)
    d = C.dist_to(illum)
    s = np.where(d <= r0 + 3 * sigma, np.exp(-np.maximum(d - r0, 0) ** 2 / (2 * sigma ** 2)), 0).astype(np.float32)
    return (1 - (1 - w_min) * s).astype(np.float32)


def material_h29(img, isd):
    ME = C.ME
    P = PARAMS
    noise = ME.estimate_noise(img)
    fine = ME.boundary_strength(img, isd, 4.0, 8, 0.06, 0.03, guard=1.5, noise=noise)
    r = ME.detect(img, isd)
    support = cv2.dilate(r["coarse_edges"].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    S, T = fine["strength"], fine["theta"]
    H, W = S.shape
    rr, cc = np.mgrid[0:H, 0:W].astype(np.float32)
    dy, dx = np.sin(T), np.cos(T)
    a = ndi.map_coordinates(S, [rr + dy, cc + dx], order=1, mode="nearest")
    b = ndi.map_coordinates(S, [rr - dy, cc - dx], order=1, mode="nearest")
    fcand = (S * ((S >= a) & (S >= b))) > P["lo"]
    f16 = r["fine_strength"].astype(np.float16).astype(np.float32)
    pre = fcand & (support | (f16 >= P["h29_fine_skip"]))
    lab, n = ndi.label(pre, structure=np.ones((3, 3)))
    ln = np.bincount(lab.ravel(), minlength=n + 1)
    ln[0] = 0
    return pre & (ln >= P["min_len"])[lab], r["edges"].astype(bool)


def run_image(img, isd, raw, gw):
    """{variant: (illum, material, w_illum)} plus the frozen baseline under 'baseline'."""
    import make_benchmark as MB
    import walkthrough_h35 as H
    mat2, mat0 = material_h29(img, isd)
    sp = PARAMS["soft"]
    out = {}
    base = raw & ~(C.dist_to(mat0) <= PARAMS["remove_px"])
    out["baseline"] = (base, mat0, w_illum(base, BASELINE_SOFT["r0"], BASELINE_SOFT["sigma"]))
    il1 = raw & ~(C.dist_to(mat2) <= PARAMS["remove_px"])
    out["candidate1"] = (il1, mat2, w_illum(il1, sp["r0"], sp["sigma"]))
    mats, diag = H.run_configs(img, isd, mat2, raw, MB.geom_regions(gw))
    m35 = mats["H35 (all constraints)"]
    il35 = raw & ~(C.dist_to(m35) <= PARAMS["remove_px"])
    out["c1_h35"] = (il35, m35, w_illum(il35, sp["r0"], sp["sigma"]))
    return out, diag["H35 (all constraints)"]


def check_frozen():
    for v in VARIANTS:
        m = json.loads((FROZEN / v / "MANIFEST.json").read_text())
        bad = [p for p, h in m["code"].items() if sha(C.CODEBASE / p) != h]
        if sha(FROZEN / v / "params.json") != m["params_sha256"]:
            bad.append(f"frozen/{v}/params.json")
        if bad:
            raise SystemExit(f"{v}: frozen files changed: {bad}")


# ---------------------------------------------------------------- run
def _run_one(job):
    cv2.setNumThreads(1)
    stem, img_p, isd_p, raw_p, geom_p, out = job
    img = C.load_rgb(img_p)
    isd = cv2.imread(str(isd_p), cv2.IMREAD_UNCHANGED)
    raw = np.load(raw_p)["illum"].astype(bool)
    gw = np.load(geom_p)["w"].astype(np.float32)
    res, diag = run_image(img, isd, raw, gw)
    for v, (il, mat, wi) in res.items():
        (Path(out) / v).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(Path(out) / v / f"{stem}.npz", illum=il, material=mat, w_illum=wi)
    return stem, diag["n_rel"], diag["n_cand"]


def cmd_run(a):
    check_frozen()
    jobs = [(s, Path(a.img_dir) / f"{s}.tif", Path(a.isd_dir) / f"{s}_isd.tiff", Path(a.raw_dir) / f"{s}.npz",
             Path(a.geom_dir) / f"{s}.npz", a.out) for s in a.stems]
    with ProcessPoolExecutor(a.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        for s, nr, nc in ex.map(_run_one, jobs):
            print(f"{s}: H35 released {nr} / {nc} candidate px", flush=True)
    log = dict(at=dt.datetime.now().isoformat(timespec="seconds"), stems=a.stems, out=str(a.out),
               manifests={v: sha(FROZEN / v / "MANIFEST.json") for v in VARIANTS})
    (Path(a.out) / "run_log.json").write_text(json.dumps(log, indent=1))


# ---------------------------------------------------------------- verify (dev only)
def _verify_one(job):
    cv2.setNumThreads(1)
    import walkthrough as W
    import walkthrough_step3 as S3
    import walkthrough_gate as G
    import make_benchmark as MB
    import walkthrough_h35 as H
    stem, cfg = job
    img = C.load_rgb(cfg["img"][stem])
    isd = cv2.imread(str(cfg["isd"][stem]), cv2.IMREAD_UNCHANGED)
    raw = np.load(cfg["raw"] / f"{stem}.npz")["illum"].astype(bool)
    gw = np.load(cfg["geom"] / f"{stem}.npz")["w"].astype(np.float32)
    res, _ = run_image(img, isd, raw, gw)
    det = np.load(cfg["det"] / f"{stem}.npz")
    out = dict(baseline_illum=bool(np.array_equal(res["baseline"][0], det["illum"].astype(bool))),
               baseline_material=bool(np.array_equal(res["baseline"][1], det["material"].astype(bool))))
    il1_ref = S3.h29_mask(stem, raw)[0]
    out["c1_illum"] = bool(np.array_equal(res["candidate1"][0], il1_ref))
    wi_ref, _ = G.soft_map(il1_ref, 1, 1)
    out["c1_w_lt05_mismatch_px"] = int(((res["candidate1"][2] < 0.5) ^ (wi_ref < 0.5)).sum())
    out["c1_w_maxdiff"] = float(np.abs(res["candidate1"][2] - wi_ref).max())
    sp = np.load(W.CACHE / "me" / f"{stem}_supp.npz")
    me = np.load(W.CACHE / "me" / f"{stem}_me.npz")
    pre = sp["fcand"].astype(bool) & (sp["support"].astype(bool) | (me["fine"].astype(np.float32) >= 8))
    lab, n = ndi.label(pre, structure=np.ones((3, 3)))
    ln = np.bincount(lab.ravel(), minlength=n + 1)
    ln[0] = 0
    mat2_ref = pre & (ln >= 10)[lab]
    out["c1_material"] = bool(np.array_equal(res["candidate1"][1], mat2_ref))
    mats, _ = H.run_configs(img, isd, mat2_ref, raw, MB.geom_regions(gw))
    il35_ref = raw & ~(C.dist_to(mats["H35 (all constraints)"]) <= 2)
    out["h35_illum"] = bool(np.array_equal(res["c1_h35"][0], il35_ref))
    wb_ref = S3.soft_fixed(det["illum"].astype(bool), 2, 1)
    out["baseline_w_lt05_mismatch_px"] = int(((res["baseline"][2] < 0.5) ^ (wb_ref < 0.5)).sum())
    return stem, out


def cmd_verify(a):
    import walkthrough as W
    cfg = W.set_config("dev")
    with ProcessPoolExecutor(a.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        res = dict(ex.map(_verify_one, [(s, cfg) for s in cfg["stems"]]))
    for s, o in res.items():
        print(s, o)
    ok = all(o["baseline_illum"] and o["baseline_material"] and o["c1_illum"] and o["c1_material"] and o["h35_illum"]
             and o["c1_w_lt05_mismatch_px"] == 0 and o["baseline_w_lt05_mismatch_px"] == 0 for o in res.values())
    (C.OUT / "frozen_verify").mkdir(parents=True, exist_ok=True)
    (C.OUT / "frozen_verify" / "candidates_v2_dev.json").write_text(json.dumps(dict(ok=ok, images=res), indent=1))
    print("VERIFY", "OK" if ok else "FAILED")
    if not ok:
        raise SystemExit(1)


def cmd_freeze(a):
    for v in VARIANTS:
        d = FROZEN / v
        if (d / "MANIFEST.json").exists():
            raise SystemExit(f"{d} already frozen")
    vr = json.loads((C.OUT / "frozen_verify" / "candidates_v2_dev.json").read_text())
    if not vr["ok"]:
        raise SystemExit("run verify first")
    now = dt.datetime.now().isoformat(timespec="seconds")
    desc = {"candidate1": "step - material + H29 (coarse check skipped where fine strength >= 8) + soft map plateau 1 / sigma 1",
            "c1_h35": "candidate 1 + H35 (constrained additive term, all constraints) releasing material pixels before subtraction"}
    for v in VARIANTS:
        d = FROZEN / v
        d.mkdir(parents=True, exist_ok=True)
        p = dict(PARAMS)
        if v == "candidate1":
            p.pop("h35")
        (d / "params.json").write_text(json.dumps(p, indent=1))
        (d / "MANIFEST.json").write_text(json.dumps(dict(frozen_at=now, name=v, description=desc[v], params="params.json",
                                                         params_sha256=sha(d / "params.json"),
                                                         code={c: sha(C.CODEBASE / c) for c in CODE},
                                                         dev_verify=str(C.OUT / "frozen_verify" / "candidates_v2_dev.json"),
                                                         dev_verify_sha256=sha(C.OUT / "frozen_verify" / "candidates_v2_dev.json")), indent=1))
        (d / "README.md").write_text(f"# {v} (frozen {now})\n\n{desc[v]}.\n\nRun: `illumination_edge/run.sh candidates_v2.py run ...` "
                                     "(see its docstring). Read-only; `run` refuses to start if any file in MANIFEST.json changed. "
                                     "Selected on dev v2 (not an unbiased estimate); validation: `VALIDATION_PROTOCOL.md`.\n")
        for f in ("params.json", "MANIFEST.json", "README.md"):
            (d / f).chmod(0o444)
    print("frozen:", ", ".join(VARIANTS), now)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("verify", "run"):
        s = sub.add_parser(n)
        s.add_argument("--workers", type=int, default=6)
        if n == "run":
            s.add_argument("--stems", nargs="+", required=True)
            for k in ("img-dir", "isd-dir", "raw-dir", "geom-dir", "out"):
                s.add_argument(f"--{k}", required=True)
    sub.add_parser("freeze")
    a = ap.parse_args()
    cv2.setNumThreads(1)
    {"verify": cmd_verify, "run": cmd_run, "freeze": cmd_freeze}[a.cmd](a)


if __name__ == "__main__":
    main()
