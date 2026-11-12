#!/usr/bin/env python3
"""Downstream export: smoothness-loss weights for three detector arms, with the soft-map width as a declared loss
hyperparameter. Wraps the frozen runner (candidates_v2.py, unchanged; its manifest check runs first).

    illumination_edge/run.sh export_weights.py run --stems S1 S2 ... --img-dir I --isd-dir D --raw-dir R --geom-dir G \\
        --out O [--arms step_minus_material candidate1 c1_h35] [--soft-r0 R0 --soft-sigma SG]
    illumination_edge/run.sh export_weights.py verify     # dev: default widths reproduce the frozen runner bit-identically

Arms (detections are frozen; only the loss-side soft map is a free choice):
  step_minus_material  frozen step - material                         (frozen soft width r0 2, sigma 1)
  candidate1           step - material + H29                          (frozen soft width r0 1, sigma 1)
  c1_h35               candidate 1 + H35 (all constraints)            (frozen soft width r0 1, sigma 1)
Soft-map width (loss hyperparameter): soft = exp(-max(d - r0, 0)^2 / (2 sigma^2)) for d <= r0 + 3 sigma, d = distance
to the arm's illumination pixels; w_illum = 1 - 0.95 soft; w_union = clip(min(geom_v1_1 w, w_illum), 0.05, 1) (as
candidates.py). --soft-r0 / --soft-sigma set the same width for every arm (so arms differ only in their detections);
omitted, each arm uses its frozen width. The width used is written to <out>/meta.json and to every npz (soft_r0,
soft_sigma), and must be reported with any downstream result as a loss hyperparameter.
Outputs: <out>/<arm>/<stem>.npz with illum (bool), w_illum (float32), w_union (float32), soft_r0, soft_sigma.
"""

import argparse
import datetime as dt
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import common as C
import candidates_v2 as CV

ARMS = {"step_minus_material": ("baseline", (2.0, 1.0)), "candidate1": ("candidate1", (1.0, 1.0)), "c1_h35": ("c1_h35", (1.0, 1.0))}
W_MIN = 0.05


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _one(job):
    cv2.setNumThreads(1)
    stem, img_p, isd_p, raw_p, geom_p, out, arms, width = job
    img = C.load_rgb(img_p)
    isd = cv2.imread(str(isd_p), cv2.IMREAD_UNCHANGED)
    raw = np.load(raw_p)["illum"].astype(bool)
    gw = np.load(geom_p)["w"].astype(np.float32)
    if gw.shape != raw.shape:
        raise ValueError(f"{stem}: geom w {gw.shape} vs image {raw.shape}")
    res, _ = CV.run_image(img, isd, raw, gw)
    for arm in arms:
        key, frozen_w = ARMS[arm]
        r0, sg = width if width else frozen_w
        il = res[key][0]
        wi = CV.w_illum(il, r0, sg, W_MIN)
        wu = np.clip(np.minimum(gw, wi), W_MIN, 1).astype(np.float32)
        (Path(out) / arm).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(Path(out) / arm / f"{stem}.npz", illum=il, w_illum=wi, w_union=wu, soft_r0=np.float32(r0), soft_sigma=np.float32(sg))
    return stem


def run(stems, img_dir, isd_dir, raw_dir, geom_dir, out, arms, width, workers):
    CV.check_frozen()
    Path(out).mkdir(parents=True, exist_ok=True)
    jobs = [(s, Path(img_dir) / f"{s}.tif", Path(isd_dir) / f"{s}_isd.tiff", Path(raw_dir) / f"{s}.npz", Path(geom_dir) / f"{s}.npz",
             str(out), arms, width) for s in stems]
    with ProcessPoolExecutor(workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        list(ex.map(_one, jobs))
    meta = dict(at=dt.datetime.now().isoformat(timespec="seconds"), stems=list(stems), arms=list(arms),
                soft_width={a: dict(r0=(width or ARMS[a][1])[0], sigma=(width or ARMS[a][1])[1],
                                    source="declared (--soft-r0/--soft-sigma)" if width else "frozen arm default") for a in arms},
                w_min=W_MIN, w_union="clip(min(geom_v1_1 w, w_illum), 0.05, 1)", exporter_sha256=sha(__file__),
                manifests={v: sha(CV.FROZEN / v / "MANIFEST.json") for v in CV.VARIANTS})
    (Path(out) / "meta.json").write_text(json.dumps(meta, indent=1))


def cmd_run(a):
    width = None
    if (a.soft_r0 is None) != (a.soft_sigma is None):
        raise SystemExit("give both --soft-r0 and --soft-sigma, or neither")
    if a.soft_r0 is not None:
        width = (float(a.soft_r0), float(a.soft_sigma))
    run(a.stems, a.img_dir, a.isd_dir, a.raw_dir, a.geom_dir, a.out, a.arms, width, a.workers)


def cmd_verify(a):
    """Dev only: default widths reproduce the frozen runner's illum and w_illum (validation dry-run outputs)."""
    import validation as V
    cfg = V.config("dev")
    out = C.OUT / "export_verify_dev"
    run(cfg["stems"], C.IMAGE_DIR, C.ISD_DIR, cfg["raw"], cfg["geom"], out, list(ARMS), None, a.workers)
    ref = C.OUT / "validation" / "dev_dryrun" / "det"
    ok = True
    for s in cfg["stems"]:
        for arm, (key, _) in ARMS.items():
            z, r = np.load(out / arm / f"{s}.npz"), np.load(ref / key / f"{s}.npz")
            e1, e2 = np.array_equal(z["illum"], r["illum"]), np.array_equal(z["w_illum"], r["w_illum"])
            ok &= e1 and e2
            if not (e1 and e2):
                print(s, arm, "illum", e1, "w_illum", e2)
    print("VERIFY", "OK" if ok else "FAILED")
    if not ok:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--stems", nargs="+", required=True)
    for k in ("img-dir", "isd-dir", "raw-dir", "geom-dir", "out"):
        r.add_argument(f"--{k}", required=True)
    r.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    r.add_argument("--soft-r0", type=float, help="loss hyperparameter: soft-map plateau (px), all arms")
    r.add_argument("--soft-sigma", type=float, help="loss hyperparameter: soft-map fall-off sigma (px), all arms")
    for p in (r, sub.add_parser("verify")):
        p.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    cv2.setNumThreads(1)
    {"run": cmd_run, "verify": cmd_verify}[a.cmd](a)


if __name__ == "__main__":
    main()
