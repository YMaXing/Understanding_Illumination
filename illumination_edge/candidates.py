#!/usr/bin/env python3
"""The three frozen illumination-edge candidates (Phase 6) and two untuned baselines, on any image + ISD map.

    illumination_edge/run.sh candidates.py run IMAGE_OR_DIR --isd-dir D --out DIR [--geom-dir G]
                                           [--candidates step_minus_material phase4 variant_c] [--baselines]
                                           [--sweep] [--workers 4]
    illumination_edge/run.sh candidates.py verify [--workers 8]    # hashes + bitwise check against the dev detections
    illumination_edge/run.sh candidates.py freeze                  # once: frozen/MANIFEST.json (refuses to overwrite)

Candidates (frozen/<name>/params.json and README.md; nothing was tuned on real pairs):
  step_minus_material  ../edges step detector at its defaults, minus every step pixel within 2 px of a material edge
                       (log_chromaticity/material_edges.detect at its defaults, own noise fit, raw ISD map). The
                       Phase 3 reference without its geometric mask (dev name: diag_mat / ref_nogeom).
  phase4               the Phase 4 detector (illum_edges.py) at its tuned parameters (dev name: p4).
  variant_c            Phase 4 + contour veto + coincident carry + ambiguous class (ablations.py variant C, dev name:
                       ablC), at its tuned parameters.
Baselines (--baselines; the ../edges step detector's own defaults, no tuning): step_raw (all step edges) and
ref_w0.5 (step minus geometric (geom_v1_1 w < 0.5) and material edges within 2 px; needs --geom-dir).

Inputs: 3-channel uint16 linear TIFFs; ISD maps <stem>_isd.tiff (the resize-512 ViT maps of
log_chromaticity/make_isd_and_logchroma.py, as on the dev set); optional geom_v1_1 npz <stem>.npz (w, sky_mask).
Outputs, per candidate and image, DIR/<candidate>/<stem>.npz:
  illum, ambiguous, material    bool masks (1-px lines; material = that candidate's material edges)
  soft                          float16 soft illumination map in [0, 1]:
                                  max over classes of conf * exp(-max(d - r0, 0)^2 / (2 sigma^2)), 0 beyond r0 + 3 sigma,
                                  d = distance to the class's pixels, conf 1 (illum) / 0.5 (ambiguous), r0 2 px,
                                  sigma 1 px (OUTPUT in frozen/MANIFEST.json). Defined from the hard masks only, so it
                                  is the same construction for all three candidates (the step detector has no score)
  w_illum                       float16 smoothness weight from the illumination edges: 1 - (1 - w_min) soft, w_min 0.05
  w_union                       float16 (with --geom-dir): clip(min(geom_v1_1 w, w_illum), 0.05, 1) - the smoothness-loss
                                weight with geometric AND illumination edges relaxed. Material edges are not relaxed
                                (shading is continuous across an albedo change)
  p4_prob                       float16 (phase4, variant_c): Phase 4's logistic score at its candidate pixels, a
                                diagnostic, not calibrated
With --sweep also DIR/<candidate>/sweep/<stem>.npz: the real-curve family used on the dev set (x, packed masks of
illumination OR ambiguous): step_minus_material the step-contrast threshold r (R_GRID); phase4 lo = hi = E (E_GRID);
variant_c the contour stage on Phase 4 swept at E (ablations.SWEEP_E). DIR/run.json records versions, hashes, runtimes.

`run` refuses to start if any frozen file's SHA-256 differs from frozen/MANIFEST.json (--allow-modified overrides it
and is recorded in run.json).
"""

import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import common as C

FROZEN = C.ROOT / "frozen"
CANDIDATES = ("step_minus_material", "phase4", "variant_c")
BASELINES = ("step_raw", "ref_w0.5")
DEV_NAME = {"step_minus_material": "diag_mat", "phase4": "p4", "variant_c": "ablC", "step_raw": "step_raw",
            "ref_w0.5": "ref_w0.5"}
OUTPUT = dict(r0=2.0, sigma=1.0, amb_conf=0.5, w_min=0.05, remove_px=2.0, geom_thr=0.5)
R_GRID = [1.4, 1.5, 1.6, 1.8, 2.0, 2.3, 2.7, 3.2, 4.0, 5.0, 6.5, 8.0, 10.0, 14.0]        # = phase45_diag.R_GRID
E_GRID = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0, 13.0, 17.0, 22.0, 30.0]     # = phase45_diag.E_GRID
SWEEP_E = [2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 13.0, 17.0, 22.0]                       # = ablations.SWEEP_E
EDGES = C.CODEBASE / "edges"
CODE = {   # files whose SHA-256 is frozen (paths relative to the codebase root)
    "shared": ["illumination_edge/candidates.py", "illumination_edge/common.py", "log_chromaticity/material_edges.py",
               "log_chromaticity/pyproject.toml", "log_chromaticity/uv.lock"],
    "step_minus_material": ["edges/edges/step_edges.py", "edges/edges/canny_edges.py", "edges/edges/run_canny_batch.py",
                            "edges/edges/io.py", "edges/pyproject.toml", "edges/uv.lock"],
    "phase4": ["illumination_edge/illum_edges.py"],
    "variant_c": ["illumination_edge/illum_edges.py", "illumination_edge/contours.py", "illumination_edge/ablations.py"],
}
SCORER = ["illumination_edge/heldout.py", "illumination_edge/split_metrics.py", "illumination_edge/m_confusion.py",
          "illumination_edge/pairs_score.py", "illumination_edge/phase45_diag.py", "illumination_edge/annotate_pairs.py",
          "illumination_edge/optimize_patches.py", "illumination_edge/pairs_common.py", "illumination_edge/run.sh"]


# ---------------------------------------------------------------- freezing
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def edges_pkg():
    """The ../edges package directory (its layout: edges/<files> or edges/edges/<files>)."""
    return EDGES / "edges" if (EDGES / "edges" / "step_edges.py").exists() else EDGES


def code_files(cand):
    out = []
    for rel in CODE["shared"] + CODE[cand]:
        if rel.startswith("edges/edges/") and edges_pkg() == EDGES:
            rel = "edges/" + rel[len("edges/edges/"):]
        out.append(rel)
    return out


def frozen_params(cand):
    return json.loads((FROZEN / cand / "params.json").read_text())


def cmd_freeze(args):
    man = FROZEN / "MANIFEST.json"
    if man.exists():
        raise SystemExit(f"{man} exists: the candidates are frozen. Never edit it; a new candidate set gets a new folder.")
    M = dict(frozen_at=dt.datetime.now().isoformat(timespec="seconds"), output=OUTPUT,
             sweeps=dict(step_minus_material=R_GRID, phase4=E_GRID, variant_c=SWEEP_E), candidates={})
    for cand in CANDIDATES:
        p = FROZEN / cand / "params.json"
        M["candidates"][cand] = dict(dev_name=DEV_NAME[cand], params=f"frozen/{cand}/params.json", params_sha256=sha256(p),
                                     readme_sha256=sha256(FROZEN / cand / "README.md"),
                                     code={rel: sha256(C.CODEBASE / rel) for rel in code_files(cand)})
    M["scorer"] = {rel: sha256(C.CODEBASE / rel) for rel in SCORER}     # held-out labelling, freezing and scoring
    man.write_text(json.dumps(M, indent=1) + "\n")
    os.chmod(man, 0o444)
    print(f"froze {', '.join(CANDIDATES)} -> {man}")


def check_scorer(allow=False):
    """SHA-256 of the held-out scorer and labelling tools vs frozen/MANIFEST.json."""
    M = json.loads((FROZEN / "MANIFEST.json").read_text())
    bad = [rel for rel, h in M["scorer"].items() if sha256(C.CODEBASE / rel) != h]
    if bad and not allow:
        raise SystemExit("held-out scorer files changed since frozen/MANIFEST.json: " + ", ".join(bad) +
                         " (--allow-modified to run anyway; it is recorded)")
    return bad


def check_frozen(cands, allow=False):
    """SHA-256 of every frozen file vs frozen/MANIFEST.json. Returns the list of mismatches."""
    M = json.loads((FROZEN / "MANIFEST.json").read_text())
    bad = []
    for cand in cands:
        if cand not in M["candidates"]:
            continue
        e = M["candidates"][cand]
        if sha256(C.ROOT / e["params"]) != e["params_sha256"]:
            bad.append(e["params"])
        for rel, h in e["code"].items():
            if sha256(C.CODEBASE / rel) != h:
                bad.append(rel)
    if M["output"] != OUTPUT:
        bad.append("candidates.OUTPUT")
    bad = sorted(set(bad))
    if bad and not allow:
        raise SystemExit("frozen files changed since frozen/MANIFEST.json: " + ", ".join(bad) +
                         " (--allow-modified to run anyway; it is recorded)")
    return bad


# ---------------------------------------------------------------- pieces
def step_batch(paths, out_dir, workers):
    """The ../edges step detector at its defaults on the given TIFFs (symlinked into one flat input folder)."""
    src = out_dir.parent / f"{out_dir.name}_inputs"          # a sibling: the step CLI skips inputs under --out
    src.mkdir(parents=True, exist_ok=True)
    for p in paths:
        link = src / p.name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(Path(p).resolve())
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    cmd = ["uv", "run", "--project", str(EDGES), "python", "-m", "edges.run_canny_batch", "--detector", "step",
           "--in", str(src), "--out", str(out_dir), "--workers", str(workers), "--overwrite"]
    subprocess.run(cmd, cwd=C.CODEBASE, env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def step_contrast(path):
    z = np.load(path)
    H, W = (int(v) for v in z["shape"])
    c = np.zeros((H, W), np.float32)
    m = np.zeros((H, W), bool)
    if len(z["coords"]):
        c[z["coords"][:, 0], z["coords"][:, 1]] = z["step_contrast"]
        m[z["coords"][:, 0], z["coords"][:, 1]] = True
    return m, c, float(json.loads(str(z["meta"]))["runtime_s"])


def load_geom(geom_dir, stem, shape):
    p = Path(geom_dir) / f"{stem}.npz"
    if not p.exists():
        return None, None
    z = np.load(p)
    w = z["w"].astype(np.float32)
    if w.shape != tuple(shape):
        raise ValueError(f"{p}: geom w {w.shape} vs image {shape}")
    sky = cv2.resize(z["sky_mask"].astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    return w, sky


def soft_map(illum, amb, o=OUTPUT):
    s = np.zeros(illum.shape, np.float32)
    for m, conf in ((illum, 1.0), (amb, o["amb_conf"])):
        if m.any():
            d = C.dist_to(m)
            g = conf * np.exp(-np.maximum(d - o["r0"], 0) ** 2 / (2 * o["sigma"] ** 2))
            s = np.maximum(s, np.where(d <= o["r0"] + 3 * o["sigma"], g, 0))
    return s


def contours_from(img, isd_raw, idx, F, D, t_link):
    """contours.py build_cache for one t_link, in memory, with the cache's dtypes (so classification is identical)."""
    import contours as P5
    H, W = img.shape[:2]
    pos = np.full(H * W, -1, np.int64)
    pos[idx] = np.arange(len(idx))
    pos = pos.reshape(H, W)
    allc = np.zeros(H * W, np.float32)
    allc[idx] = 1
    dens = cv2.blur(allc.reshape(H, W), (11, 11))
    m = np.zeros(H * W, bool)
    m[idx[F["E"] >= t_link]] = True
    bs, junc = P5.branches(m.reshape(H, W))
    cs = P5.link(bs, junc)
    feats, clean = P5.contour_features(cs, F, pos, C.unit(isd_raw.astype(np.float64)), C.log_rgb(img).astype(np.float32), dens)
    return dict(shape=(H, W), D=D,
                pts=(np.vstack(cs).astype(np.int16) if cs else np.zeros((0, 2), np.int16)).astype(np.int64),
                lens=np.array([len(c) for c in cs], np.int32),
                clean=np.concatenate(clean) if clean else np.zeros(0, bool),
                f={k: np.array([x[k] for x in feats], np.float32) for k in (feats[0] if feats else {})})


def pack(masks):
    return np.stack([np.packbits(m.ravel()) for m in masks]) if masks else np.zeros((0, 0), np.uint8)


def unpack(z, shape):
    n = shape[0] * shape[1]
    return [np.unpackbits(row)[:n].reshape(shape).astype(bool) for row in z]


# ---------------------------------------------------------------- one image
def _init():
    cv2.setNumThreads(1)


def run_one(job):
    """All requested candidates on one image. Returns {name: dict(masks...)}, timings."""
    img_path, isd_path, step_npz, geom_dir, names, sweep = job
    import illum_edges as IE
    img = C.load_rgb(img_path)
    isd = cv2.imread(str(isd_path), cv2.IMREAD_UNCHANGED)
    if isd is None or isd.shape != img.shape:
        raise ValueError(f"{img_path}: ISD {isd_path} {None if isd is None else isd.shape} vs image {img.shape}")
    H, W = img.shape[:2]
    w_geom = load_geom(geom_dir, Path(img_path).stem, (H, W))[0] if geom_dir else None
    res, tm, sw = {}, {}, {}
    o = OUTPUT
    if {"step_minus_material", "step_raw", "ref_w0.5"} & set(names):
        step, contrast, t_step = step_contrast(step_npz)
        t0 = time.time()
        mat = C.ME.detect(img, isd)["edges"].astype(bool)          # as its CLI: RGB uint16 + raw ISD map
        tm["material_edges"] = time.time() - t0
        tm["step"] = t_step
        near_mat = C.dist_to(mat) <= o["remove_px"]
        none = np.zeros((H, W), bool)
        if "step_minus_material" in names:
            res["step_minus_material"] = dict(illum=step & ~near_mat, ambiguous=none, material=mat)
            if sweep:
                sw["step_minus_material"] = (R_GRID, [(contrast >= np.log(x) - 1e-5) & (contrast > 0) & ~near_mat for x in R_GRID])
        if "step_raw" in names:
            res["step_raw"] = dict(illum=step, ambiguous=none, material=none)
        if "ref_w0.5" in names:
            if w_geom is None:
                raise ValueError(f"{img_path}: ref_w0.5 needs geom_v1_1 (--geom-dir)")
            near_g = C.dist_to(w_geom < o["geom_thr"]) <= o["remove_px"]
            res["ref_w0.5"] = dict(illum=step & ~(near_g | near_mat), ambiguous=none, material=mat)
    if {"phase4", "variant_c"} & set(names):
        t0 = time.time()
        idx, F, D, _, _ = IE.candidates(img, isd)
        tm["phase4_features"] = time.time() - t0
        P4 = {**IE.DEFAULTS, **frozen_params("phase4")}
        t0 = time.time()
        p4 = IE.classify((H, W), idx, F, D, P4)
        tm["phase4_classify"] = time.time() - t0
        if "phase4" in names:
            res["phase4"] = dict(illum=p4["illum"], ambiguous=p4["ambiguous"], material=p4["material"],
                                 p4_prob=p4["prob"])
            if sweep:
                sw["phase4"] = (E_GRID, [(lambda q: q["illum"] | q["ambiguous"])(IE.classify((H, W), idx, F, D, dict(P4, lo=x, hi=x)))
                                         for x in E_GRID])
        if "variant_c" in names:
            import ablations as AB
            PC = frozen_params("variant_c")
            t0 = time.time()
            cc = contours_from(img, isd, idx, F, D, PC["contour"]["t_link"])
            pr = AB.prep_from(dict(cc), (H, W), idx, F, D, p4p=PC["phase4"])
            oc = AB.classify_variant("C", pr, PC["contour"])
            tm["variant_c_contours"] = time.time() - t0
            res["variant_c"] = dict(illum=oc["illum"], ambiguous=oc["ambiguous"], material=oc["material"], p4_prob=p4["prob"])
            if sweep:
                ms = []
                for x in SWEEP_E:
                    q = AB.classify_variant("C", AB.prep_from(dict(cc, pts=cc["pts"].copy()), (H, W), idx, F, D, E=x,
                                                              p4p=PC["phase4"]), PC["contour"])
                    ms.append(q["illum"] | q["ambiguous"])
                sw["variant_c"] = (SWEEP_E, ms)
    for name, r in res.items():
        s = soft_map(r["illum"], r["ambiguous"])
        r["soft"] = s.astype(np.float16)
        wi = 1 - (1 - o["w_min"]) * s
        r["w_illum"] = wi.astype(np.float16)
        if w_geom is not None:
            r["w_union"] = np.clip(np.minimum(w_geom, wi), o["w_min"], 1).astype(np.float16)
    return Path(img_path).stem, res, sw, tm


# ---------------------------------------------------------------- run
def write(out, stem, res, sw):
    for name, r in res.items():
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / f"{stem}.npz", **r)
        if name in sw:
            (d / "sweep").mkdir(exist_ok=True)
            xs, ms = sw[name]
            np.savez_compressed(d / "sweep" / f"{stem}.npz", x=np.array(xs, np.float64), masks=pack(ms),
                                shape=np.array(ms[0].shape))


def run(paths, isd_dir, geom_dir, out, names, sweep, workers, allow=False, note=None):
    bad = check_frozen([n for n in names if n in CANDIDATES], allow)
    out.mkdir(parents=True, exist_ok=True)
    for p in paths:
        if not (Path(isd_dir) / f"{p.stem}_isd.tiff").exists():
            raise SystemExit(f"no ISD map {Path(isd_dir) / (p.stem + '_isd.tiff')}")
    t0 = time.time()
    need_step = bool({"step_minus_material", "step_raw", "ref_w0.5"} & set(names))
    if need_step:
        step_batch(paths, out / "_step", workers)
    jobs = [(str(p), str(Path(isd_dir) / f"{p.stem}_isd.tiff"), str(out / "_step" / f"{p.stem}.npz"),
             str(geom_dir) if geom_dir else None, tuple(names), sweep) for p in paths]
    cv2.setNumThreads(1)        # before the pool forks (an active OpenCV pool can deadlock forked children)
    times = {}
    with ProcessPoolExecutor(workers, initializer=_init) as ex:
        for stem, res, sw, tm in ex.map(run_one, jobs):
            write(out, stem, res, sw)
            times[stem] = {k: round(v, 3) for k, v in tm.items()}
            print(f"{stem}: " + ", ".join(f"{n} illum {int(r['illum'].sum())} amb {int(r['ambiguous'].sum())}" for n, r in res.items()),
                  flush=True)
    rec = dict(ran_at=dt.datetime.now().isoformat(timespec="seconds"), images=[str(p) for p in paths],
               image_sha256={p.stem: sha256(p) for p in paths}, isd_dir=str(isd_dir), geom_dir=str(geom_dir) if geom_dir else None,
               names=list(names), sweep=sweep, frozen_manifest_sha256=sha256(FROZEN / "MANIFEST.json"),
               modified_frozen_files=bad, note=note, wall_s=round(time.time() - t0, 1), per_image_s=times,
               single_thread=True)
    (out / "run.json").write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def cmd_run(args):
    src = Path(args.input)
    paths = [src] if src.is_file() else C.list_images(src)
    names = list(args.candidates) + (list(BASELINES) if args.baselines else [])
    if "ref_w0.5" in names and not args.geom_dir:
        names.remove("ref_w0.5")
        print("ref_w0.5 skipped: needs --geom-dir")
    run(paths, args.isd_dir, args.geom_dir, args.out, names, args.sweep, args.workers, args.allow_modified)


# ---------------------------------------------------------------- verify: bitwise against the dev detections
def cmd_verify(args):
    import ablations as AB
    import illum_edges as IE
    import operating_curves as OC
    out = args.out
    names = list(CANDIDATES) + list(BASELINES)
    rec = run(C.list_images(), C.ISD_DIR, C.GEOM_DIR, out, names, True, args.workers)
    bad = []
    for p in C.list_images():
        s = p.stem
        for n in names:
            z = np.load(out / n / f"{s}.npz")
            ref = np.load(C.OUT / "det" / DEV_NAME[n] / f"{s}.npz")
            for k in ("illum", "ambiguous", "material"):
                a = z[k].astype(bool)
                b = ref[k].astype(bool) if k in ref.files else np.zeros_like(a)
                if n == "step_raw" and k == "material":
                    continue
                if not np.array_equal(a, b):
                    bad.append(f"{s} {n} {k}: {int((a ^ b).sum())} px differ")
        # sweeps vs the dev curve families
        so = OC.src_orig(s)
        sh = tuple(int(v) for v in np.load(out / "phase4" / "sweep" / f"{s}.npz")["shape"])
        P = {**IE.DEFAULTS, **frozen_params("phase4")}
        for n, fam in (("step_minus_material", "refnogeom:r"), ("phase4", "p4:E"), ("variant_c", "ablC:e")):
            z = np.load(out / n / "sweep" / f"{s}.npz")
            for x, m in zip(z["x"], unpack(z["masks"], sh)):
                if n == "phase4":
                    d = so.det(s, fam, x, dict(P, lo=x, hi=x))
                elif n == "variant_c":
                    d = so.det(s, fam, x, dict(dir=f"ablC_sweep/e{x:g}", cand=True))
                else:
                    d = so.det(s, fam, x, None)
                if not np.array_equal(m, d):
                    bad.append(f"{s} {n} sweep x={x:g}: {int((m ^ d).sum())} px differ")
    print(f"verify: {len(C.list_images())} dev originals, {len(names)} methods + 3 sweeps; wall {rec['wall_s']} s")
    tt = {k: np.median([t.get(k, 0) for t in rec["per_image_s"].values()]) for k in next(iter(rec["per_image_s"].values()))}
    print("median s per image (one thread each, run in parallel): " + ", ".join(f"{k} {v:.2f}" for k, v in tt.items()))
    print("verify: all identical" if not bad else "verify: DIFFERENCES\n  " + "\n  ".join(bad))
    (out / "verify.json").write_text(json.dumps(dict(differences=bad, median_s=tt), indent=1, default=float) + "\n")
    if bad:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="candidates on an image or a folder of TIFFs")
    r.add_argument("input")
    r.add_argument("--isd-dir", required=True, type=Path, help="folder of <stem>_isd.tiff (resize-512 ViT maps)")
    r.add_argument("--geom-dir", type=Path, help="folder of geom_v1_1 <stem>.npz (for w_union and ref_w0.5)")
    r.add_argument("--out", required=True, type=Path)
    r.add_argument("--candidates", nargs="+", default=list(CANDIDATES), choices=CANDIDATES)
    r.add_argument("--baselines", action="store_true", help="also step_raw and ref_w0.5 (untuned Phase 3 baselines)")
    r.add_argument("--sweep", action="store_true", help="also the real-curve families (for rule-3 scoring)")
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--allow-modified", action="store_true", help="run even if frozen files changed (recorded)")
    v = sub.add_parser("verify", help="run on the 10 dev originals and compare bit for bit with outputs/det")
    v.add_argument("--out", type=Path, default=C.OUT / "frozen_verify")
    v.add_argument("--workers", type=int, default=8)
    sub.add_parser("freeze", help="write frozen/MANIFEST.json (once)")
    args = ap.parse_args()
    dict(run=cmd_run, verify=cmd_verify, freeze=cmd_freeze)[args.cmd](args)


if __name__ == "__main__":
    main()
