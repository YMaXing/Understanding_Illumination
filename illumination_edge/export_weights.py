#!/usr/bin/env python3
"""Downstream export: smoothness-loss weights for the detector arms, with the soft-map width as a declared loss
hyperparameter. Wraps the frozen runners (candidates_v2.py, glossy_h35sb.py, bundle_v2.py, unchanged; their manifest
checks run first).

    illumination_edge/run.sh export_weights.py run --stems S1 S2 ... --img-dir I --isd-dir D --raw-dir R --geom-dir G \\
        --out O [--arms default step_minus_material ...] [--soft-r0 R0 --soft-sigma SG]
    illumination_edge/run.sh export_weights.py verify            # dev: default widths reproduce the frozen runner bit-identically
    illumination_edge/run.sh export_weights.py verify-default    # dev: "default" (= h29_h35sb) reproduces glossy_h35sb.py run exactly

WORKING DEFAULT (owner, 2026-11-15): "default" is an alias for the h29_h35sb arm (H29 + H35-SB on step - material,
frozen/h29_h35sb/). Status: working default by owner judgement; failed blind confirmation (GLOSSY_PROTOCOL.md section 0,
2026-11-15); not validated. The validated reference stays step_minus_material (frozen/MANIFEST.json; REPORT.md section
11). "default" is written to
<out>/default/, and the arm it resolves to is recorded in meta.json ("aliases", "default_arm") and in every npz ("arm").
A RUN WITHOUT --arms EXPORTS ONLY THE DEFAULT. Comparisons need both: --arms default,sm (or --arms default sm), where
"sm" is a short alias for step_minus_material, written to <out>/sm/. Arms may be given space- or comma-separated.

Arms (detections are frozen; only the loss-side soft map is a free choice):
  step_minus_material  frozen step - material                         (frozen soft width r0 2, sigma 1)
  candidate1           step - material + H29                          (frozen soft width r0 1, sigma 1)
  c1_h35               candidate 1 + H35 (all constraints)            (frozen soft width r0 1, sigma 1)
  h29                  H29 alone (candidate 1's detections)           (bundle default width r0 2, sigma 1)
  bundle               H29 + V2 colour-blind gate (bundle_v2, frozen-draft code copies)   (default r0 2, sigma 1)
  sm_h35sb             step - material + H35-SB (frozen/sm_h35sb; glossy_h35sb.run_image) (frozen soft width r0 2, sigma 1)
  h29_h35sb            H29 + H35-SB (frozen/h29_h35sb; glossy_h35sb.run_image)            (frozen soft width r0 2, sigma 1)
  default              alias for h29_h35sb (working default, not validated; see above)
  sm                   alias for step_minus_material (the validated reference)
  For the gated arm the gate m (per detected contour, applied through the nearest detection) multiplies the soft map
  at whatever width is declared: w_illum = 1 - (1 - w_illum_width) m.
Soft-map width (loss hyperparameter): soft = exp(-max(d - r0, 0)^2 / (2 sigma^2)) for d <= r0 + 3 sigma, d = distance
to the arm's illumination pixels; w_illum = 1 - 0.95 soft; w_union = clip(min(geom_v1_1 w, w_illum), 0.05, 1) (as
candidates.py). --soft-r0 / --soft-sigma set the same width for every arm (so arms differ only in their detections);
omitted, each arm uses its frozen width. The width used is written to <out>/meta.json and to every npz (soft_r0,
soft_sigma), and must be reported with any downstream result as a loss hyperparameter.
Outputs: <out>/<arm>/<stem>.npz with illum (bool), w_illum (float32), w_union (float32), soft_r0, soft_sigma, arm (the
resolved arm name).
"""

import argparse
import datetime as dt
import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import bundle_v2 as BV          # first: puts the bundle's frozen-draft code copies on sys.path
import common as C
import candidates_v2 as CV
import glossy_h35sb as GH

ARMS = {"step_minus_material": ("baseline", (2.0, 1.0)), "candidate1": ("candidate1", (1.0, 1.0)), "c1_h35": ("c1_h35", (1.0, 1.0)),
        "h29": ("h29", (2.0, 1.0)), "bundle": ("bundle", (2.0, 1.0)), "sm_h35sb": ("sm_h35sb", (2.0, 1.0)), "h29_h35sb": ("h29_h35sb", (2.0, 1.0))}
BUNDLE_ARMS = {"h29", "bundle"}            # computed by bundle_v2 (frozen-draft code copies)
H35SB_ARMS = {"sm_h35sb", "h29_h35sb"}     # computed by glossy_h35sb.run_image (frozen/sm_h35sb, frozen/h29_h35sb)
ALIASES = {"default": "h29_h35sb",         # working default (owner, 2026-11-15; development evidence, NOT validated)
           "sm": "step_minus_material"}      # the validated reference, short name (2026-11-15)
DEFAULT_STATUS = ("working default by owner judgement; failed blind confirmation; not validated "
                  "(validated reference: step_minus_material, frozen/MANIFEST.json)")
resolve = lambda a: ALIASES.get(a, a)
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
    real = {resolve(a) for a in arms}
    res = CV.run_image(img, isd, raw, gw)[0] if real - BUNDLE_ARMS - H35SB_ARMS else {}
    gates = BV.arm_gates(img, isd, raw, BV.params())[0] if real & BUNDLE_ARMS else {}
    sb = GH.run_image(img, isd, raw, gw) if real & H35SB_ARMS else {}
    for arm in arms:
        key, frozen_w = ARMS[resolve(arm)]
        r0, sg = width if width else frozen_w
        if resolve(arm) in H35SB_ARMS:
            il = sb[key][0]
            wi = CV.w_illum(il, r0, sg, W_MIN)
            wu = np.clip(np.minimum(gw, wi), W_MIN, 1).astype(np.float32)
        elif resolve(arm) in BUNDLE_ARMS:
            mask, mm = gates[key]
            rr = BV.apply_width(mask, mm, r0, sg, W_MIN, gw)
            il, wi, wu = rr["illum"], rr["w_illum"], rr["w_union"]
        else:
            il = res[key][0]
            wi = CV.w_illum(il, r0, sg, W_MIN)
            wu = np.clip(np.minimum(gw, wi), W_MIN, 1).astype(np.float32)
        (Path(out) / arm).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(Path(out) / arm / f"{stem}.npz", illum=il, w_illum=wi, w_union=wu, soft_r0=np.float32(r0), soft_sigma=np.float32(sg),
                            arm=np.array(resolve(arm)))
    return stem


def run(stems, img_dir, isd_dir, raw_dir, geom_dir, out, arms, width, workers):
    CV.check_frozen()
    real = {resolve(x) for x in arms}
    bundle_manifest = BV.check_manifest() if real & BUNDLE_ARMS else None
    if real & H35SB_ARMS:
        GH.check_frozen()
    Path(out).mkdir(parents=True, exist_ok=True)
    jobs = [(s, Path(img_dir) / f"{s}.tif", Path(isd_dir) / f"{s}_isd.tiff", Path(raw_dir) / f"{s}.npz", Path(geom_dir) / f"{s}.npz",
             str(out), arms, width) for s in stems]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        list(ex.map(_one, jobs))
    meta = dict(at=dt.datetime.now().isoformat(timespec="seconds"), stems=list(stems), arms=list(arms),
                arm_resolved={a: resolve(a) for a in arms}, aliases=dict(ALIASES), default_arm=ALIASES["default"], default_status=DEFAULT_STATUS,
                soft_width={a: dict(r0=(width or ARMS[resolve(a)][1])[0], sigma=(width or ARMS[resolve(a)][1])[1],
                                    source="declared (--soft-r0/--soft-sigma)" if width else "frozen arm default") for a in arms},
                w_min=W_MIN, w_union="clip(min(geom_v1_1 w, w_illum), 0.05, 1)", exporter_sha256=sha(__file__),
                manifests={v: sha(CV.FROZEN / v / "MANIFEST.json") for v in CV.VARIANTS},
                h35sb_manifests={v: sha(GH.FROZEN / v / "MANIFEST.json") for v in GH.NAMES} if real & H35SB_ARMS else None,
                bundle=dict(manifest=bundle_manifest, code_dir=str(BV.CODE_DIR), params_sha256=sha(BV.DRAFT / "params.json")) if bundle_manifest else None)
    (Path(out) / "meta.json").write_text(json.dumps(meta, indent=1))


def cmd_run(a):
    a.arms = [x for v in a.arms for x in v.split(",") if x]
    bad = [x for x in a.arms if x not in ALIASES and x not in ARMS]
    if bad:
        raise SystemExit(f"unknown arm(s) {bad}; choose from {list(ALIASES) + list(ARMS)}")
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
    base_arms = [x for x in ARMS if x not in BUNDLE_ARMS | H35SB_ARMS]   # bundle / H35-SB arms: verify-bundle / verify-default
    run(cfg["stems"], C.IMAGE_DIR, C.ISD_DIR, cfg["raw"], cfg["geom"], out, base_arms, None, a.workers)
    ref = C.OUT / "validation" / "dev_dryrun" / "det"
    ok = True
    for s in cfg["stems"]:
        for arm, (key, _) in ARMS.items():
            if arm in BUNDLE_ARMS | H35SB_ARMS:
                continue
            z, r = np.load(out / arm / f"{s}.npz"), np.load(ref / key / f"{s}.npz")
            e1, e2 = np.array_equal(z["illum"], r["illum"]), np.array_equal(z["w_illum"], r["w_illum"])
            ok &= e1 and e2
            if not (e1 and e2):
                print(s, arm, "illum", e1, "w_illum", e2)
    print("VERIFY", "OK" if ok else "FAILED")
    if not ok:
        raise SystemExit(1)


def cmd_verify_bundle(a):
    """Dev v2 + the 15: the exported h29 / bundle arms at default width equal the bundle runner (bundle_v2.run_image)
    array for array (illum, w_illum, w_union)."""
    import validation as V
    out = C.OUT / "export_verify_bundle"
    diffs, n = 0, 0
    for setname in ("dev", "heldout"):
        cfg = V.config(setname)
        groups = {}
        for s in cfg["stems"]:
            groups.setdefault((str(Path(cfg["img"][s]).parent), str(Path(cfg["isd"][s]).parent)), []).append(s)
        for (idir, sdir), ss in groups.items():
            run(ss, idir, sdir, cfg["raw"], cfg["geom"], out / setname, ["h29", "bundle"], None, a.workers)
        for s in cfg["stems"]:
            img = C.load_rgb(cfg["img"][s])
            isd = cv2.imread(str(cfg["isd"][s]), cv2.IMREAD_UNCHANGED)
            raw = np.load(cfg["raw"] / f"{s}.npz")["illum"].astype(bool)
            gw = np.load(cfg["geom"] / f"{s}.npz")["w"].astype(np.float32)
            ref, _ = BV.run_image(img, isd, raw, gw)
            for arm in ("h29", "bundle"):
                z = np.load(out / setname / arm / f"{s}.npz")
                for k in ("illum", "w_illum", "w_union"):
                    diffs += not np.array_equal(z[k], ref[arm][k])
                n += 1
    print(f"export vs bundle runner: {n} image-arms, arrays differing {diffs} | VERIFY", "OK" if diffs == 0 else "FAILED")
    (C.OUT / "export_verify_bundle" / "verify.json").write_text(json.dumps(dict(ok=diffs == 0, image_arms=n, arrays_differing=diffs), indent=1))


def cmd_verify_default(a):
    """Dev v2 (10) + the 15: the exported "default" (and h29_h35sb, sm_h35sb) at the frozen width equal the frozen runner
    (glossy_h35sb.py run) output array for array (illum, w_illum), and default == h29_h35sb byte for byte."""
    import subprocess
    import sys
    import validation as V
    out = C.OUT / "export_verify_default"
    diffs, n, rows = 0, 0, []
    for setname in ("dev", "heldout"):
        cfg = V.config(setname)
        groups = {}
        for s in cfg["stems"]:
            groups.setdefault((str(Path(cfg["img"][s]).parent), str(Path(cfg["isd"][s]).parent)), []).append(s)
        for (idir, sdir), ss in groups.items():
            run(ss, idir, sdir, cfg["raw"], cfg["geom"], out / setname / "export", ["default", "h29_h35sb", "sm_h35sb"], None, a.workers)
            subprocess.run([sys.executable, str(Path(__file__).with_name("glossy_h35sb.py")), "run", "--stems", *ss, "--img-dir", idir, "--isd-dir", sdir,
                            "--raw-dir", str(cfg["raw"]), "--geom-dir", str(cfg["geom"]), "--out", str(out / setname / "frozen_runner"),
                            "--workers", str(a.workers)], check=True)
        meta = json.loads((out / setname / "export" / "meta.json").read_text())
        assert meta["arm_resolved"]["default"] == "h29_h35sb" == meta["default_arm"]
        for s in cfg["stems"]:
            for arm, ref_arm in (("default", "h29_h35sb"), ("h29_h35sb", "h29_h35sb"), ("sm_h35sb", "sm_h35sb")):
                z = np.load(out / setname / "export" / arm / f"{s}.npz")
                r = np.load(out / setname / "frozen_runner" / ref_arm / f"{s}.npz")
                d = [k for k in ("illum", "w_illum") if not np.array_equal(z[k], r[k])]
                d += [] if str(z["arm"]) == ref_arm else ["arm"]
                diffs += len(d)
                n += 1
                if d:
                    rows.append((setname, s, arm, d))
            zd, zh = np.load(out / setname / "export" / "default" / f"{s}.npz"), np.load(out / setname / "export" / "h29_h35sb" / f"{s}.npz")
            diffs += sum(not np.array_equal(zd[k], zh[k]) for k in ("illum", "w_illum", "w_union"))
    ok = diffs == 0
    (out / "verify.json").write_text(json.dumps(dict(at=dt.datetime.now().isoformat(timespec="seconds"), ok=ok, image_arms=n, arrays_differing=diffs,
                                                     differing=rows, default_arm=ALIASES["default"]), indent=1))
    print(f"export default / H35-SB arms vs frozen runner: {n} image-arms, arrays differing {diffs} | VERIFY", "OK" if ok else "FAILED")
    if not ok:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--stems", nargs="+", required=True)
    for k in ("img-dir", "isd-dir", "raw-dir", "geom-dir", "out"):
        r.add_argument(f"--{k}", required=True)
    r.add_argument("--arms", nargs="+", default=["default"], metavar="ARM",
                   help="arms, space- or comma-separated, from: " + ", ".join(list(ALIASES) + list(ARMS)) + ". Without --arms only the "
                        "default (= h29_h35sb, the working default; not validated) is exported; comparisons need --arms default,sm")
    r.add_argument("--soft-r0", type=float, help="loss hyperparameter: soft-map plateau (px), all arms")
    r.add_argument("--soft-sigma", type=float, help="loss hyperparameter: soft-map fall-off sigma (px), all arms")
    for p in (r, sub.add_parser("verify"), sub.add_parser("verify-bundle"), sub.add_parser("verify-default")):
        p.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    cv2.setNumThreads(1)
    {"run": cmd_run, "verify": cmd_verify, "verify-bundle": cmd_verify_bundle, "verify-default": cmd_verify_default}[a.cmd](a)


if __name__ == "__main__":
    main()
