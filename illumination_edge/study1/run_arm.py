#!/usr/bin/env python3
"""Study 1 arm runner: the frozen default (h29_h35sb) with any combination of the upgrades {U1, U2, J}.

    illumination_edge/run.sh study1/run_arm.py run --arm none [--stems ...] [--workers 6]
    illumination_edge/run.sh study1/run_arm.py parity [--workers 6]
    illumination_edge/run.sh study1/run_arm.py list

Pipeline (every arm):
  base material (with U1 if active) -> H29 -> H35-SB -> U2 union (if active) -> J relabel (if active)
  -> subtraction (illum = raw step & ~(distance to material <= 2)) -> w_illum (soft map plateau 2 / sigma 1, w_min 0.05)
Base material and H29: study1/material_u1.py (copies of material_edges / candidates_v2.material_h29 that accept a
scalar or per-pixel alpha). H35-SB: glossy_h35sb.sb_material, imported unchanged. Subtraction and w_illum:
candidates_v2.w_illum, imported unchanged.

Output, in the frozen format (pairs_score.py reads it unchanged):
  outputs/study1/<arm>/det/<stem>.npz        illum (bool), material (bool), w_illum (float32)
  outputs/study1/<arm>/extra/<stem>.npz      arm-specific intermediates (never read by the scorer)
  outputs/study1/<arm>/run_log.json          arm config, frozen-manifest hashes, code hashes
Refuses to start if any frozen file of the default changed, and refuses non-dev images.

parity: runs arm `none` on the 10 dev images and checks, bit for bit,
  (1) the copied functions at the frozen parameters: material_u1.boundary_strength (fine, radius 4) against
      material_edges.boundary_strength, and material_u1.material_h29 against candidates_v2.material_h29;
  (2) arm `none` against a fresh run of the frozen runner (glossy_h35sb.py run) and against the detections behind
      records.json (outputs/failure_review/dev_default/det/h29_h35sb), for illum, material and w_illum.
parity-coarse: the copied boundary_strength in detect's coarse configuration (half resolution, radius 6, guard 1.0,
  noise / 4) and every output of material_u1.detect_parts against material_edges.detect, at alpha 0.06
  (-> outputs/study1/parity_coarse.json).
"""

import argparse
import datetime as dt
import json
import multiprocessing
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import s1common as S

import cv2
import numpy as np

import common as C

# ---------------------------------------------------------------- arms
# u1: dict(alpha=<float>) or dict(policy="P2", k=..., alpha_min=..., alpha_max=...)
# u2: dict(...) texture channel config (Phase 2); j: dict(...) junction test config (Phase 3)
ARMS = {
    "none": dict(u1=None, u2=None, j=None),
}
CODE = ["illumination_edge/study1/run_arm.py", "illumination_edge/study1/material_u1.py", "illumination_edge/study1/s1common.py"]


def arm_cfg(name):
    if name in ARMS:
        return ARMS[name]
    p = S.OUT / "arms" / f"{name}.json"            # arms defined by later phases are stored as JSON
    if p.exists():
        return json.loads(p.read_text())
    raise SystemExit(f"unknown arm {name!r}; known: {sorted(ARMS)} + {sorted(x.stem for x in (S.OUT / 'arms').glob('*.json'))}")


def u1_alpha(cfg, stem, img, isd):
    u = cfg.get("u1")
    if not u:
        return 0.06
    if "alpha" in u:
        return float(u["alpha"])
    import u1_policy as UP                        # Phase 1 (per-pixel alpha)
    return UP.alpha_map(u, stem, img, isd)


def run_image(stem, cfg):
    import candidates_v2 as CV
    import glossy_h35sb as GS
    import make_benchmark as MB
    import material_u1 as MU
    img, isd, raw, gw = S.load_inputs(stem)
    extra = {}
    alpha = u1_alpha(cfg, stem, img, isd)
    mat29, mat0 = MU.material_h29(img, isd, alpha=alpha)
    regions = MB.geom_regions(gw)
    m = GS.sb_material(img, isd, raw, mat29, regions)
    extra["mat_h35sb"] = m
    if cfg.get("u2"):
        import u2_texture as U2                   # Phase 2
        tex, ex2 = U2.material_tex(stem, img, isd, raw, m, cfg["u2"])
        extra.update(ex2)
        m = m | tex
    if cfg.get("j"):
        import j_junction as J                    # Phase 3
        m, exj = J.relabel(stem, img, isd, raw, m, cfg["j"])
        extra.update(exj)
    il = raw & ~(C.dist_to(m) <= S.REMOVE_PX)
    wi = CV.w_illum(il, S.SOFT["r0"], S.SOFT["sigma"], S.SOFT["w_min"])
    return il, m, wi, extra


def _run_one(job):
    cv2.setNumThreads(1)
    stem, name, cfg = job
    il, m, wi, extra = run_image(stem, cfg)
    d = S.OUT / name
    (d / "det").mkdir(parents=True, exist_ok=True)
    (d / "extra").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "det" / f"{stem}.npz", illum=il, material=m, w_illum=wi)
    if extra:
        np.savez_compressed(d / "extra" / f"{stem}.npz", **extra)
    return stem


def run_arm(name, stems, workers):
    S.assert_dev(stems)
    man = S.check_frozen()
    cfg = arm_cfg(name)
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        for s in ex.map(_run_one, [(s, name, cfg) for s in stems]):
            print(name, s, flush=True)
    log = dict(at=dt.datetime.now().isoformat(timespec="seconds"), arm=name, cfg=cfg, stems=stems, frozen_manifests=man,
               code={p: S.sha(C.CODEBASE / p) for p in CODE})
    (S.OUT / name / "run_log.json").write_text(json.dumps(log, indent=1))


# ---------------------------------------------------------------- parity
def _fn_parity(stem):
    cv2.setNumThreads(1)
    import candidates_v2 as CV
    import material_u1 as MU
    img, isd, _, _ = S.load_inputs(stem)
    noise = C.ME.estimate_noise(img)
    a = C.ME.boundary_strength(img, isd, 4.0, 8, 0.06, 0.03, guard=1.5, noise=noise)
    b = MU.boundary_strength(img, isd, 4.0, 8, 0.06, 0.03, guard=1.5, noise=noise)
    r = {f"bs_{k}": bool(np.array_equal(a[k], b[k])) for k in ("strength", "theta", "dmu", "dpar", "valid")}
    m29a, m0a = CV.material_h29(img, isd)
    m29b, m0b = MU.material_h29(img, isd, alpha=0.06)
    r.update(h29_material=bool(np.array_equal(m29a, m29b)), sm_material=bool(np.array_equal(m0a, m0b)),
             n_h29_px=int(m29a.sum()), n_sm_px=int(m0a.sum()))
    return stem, r


def _coarse_parity(stem):
    """Copied boundary_strength in material_edges.detect's coarse configuration (half resolution INTER_AREA, radius 6,
    guard 1.0, noise / 4), and every output of detect_parts against material_edges.detect, at alpha 0.06."""
    cv2.setNumThreads(1)
    import material_u1 as MU
    img, isd, _, _ = S.load_inputs(stem)
    H, W = img.shape[:2]
    noise = C.ME.estimate_noise(img)
    small = cv2.resize(img.astype(np.float32), (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    small_isd = cv2.resize(isd.astype(np.float32), (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    nz = [(g / 4, r2 / 4) for g, r2 in noise]
    a = C.ME.boundary_strength(small, small_isd, 6.0, 8, 0.06, 0.03, guard=1.0, noise=nz)
    b = MU.boundary_strength(small, small_isd, 6.0, 8, 0.06, 0.03, guard=1.0, noise=nz)
    r = {f"coarse_bs_{k}": bool(np.array_equal(a[k], b[k])) for k in ("strength", "theta", "dmu", "dpar", "valid")}
    da, db = C.ME.detect(img, isd), MU.detect_parts(img, isd, alpha=0.06)
    r.update({f"detect_{k}": bool(np.array_equal(da[k], db[k])) for k in da})
    r["coarse_shape"] = list(a["strength"].shape)
    return stem, r


def cmd_parity_coarse(a):
    S.check_frozen()
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        rows = dict(ex.map(_coarse_parity, S.DEV_STEMS))
    ok = all(v for r in rows.values() for v in r.values() if isinstance(v, bool))
    for s, r in rows.items():
        print(s, r, flush=True)
    (S.OUT / "parity_coarse.json").write_text(json.dumps(dict(at=dt.datetime.now().isoformat(timespec="seconds"), ok=ok, rows=rows,
                                                             code={p: S.sha(C.CODEBASE / p) for p in CODE}), indent=1))
    print("COARSE PARITY", "OK" if ok else "FAILED")
    if not ok:
        raise SystemExit(1)


def cmd_parity(a):
    stems = S.DEV_STEMS
    man = S.check_frozen()
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        fn = dict(ex.map(_fn_parity, stems))
    run_arm("none", stems, a.workers)
    ref = S.OUT / "_frozen_runner"
    subprocess.run([sys.executable, str(C.ROOT / "glossy_h35sb.py"), "run", "--stems", *stems, "--img-dir", str(C.IMAGE_DIR),
                    "--isd-dir", str(C.ISD_DIR), "--raw-dir", str(S.RAW_DIR), "--geom-dir", str(C.GEOM_DIR), "--out", str(ref),
                    "--workers", str(a.workers)], check=True)
    rows, ok = [], True
    for s in stems:
        mine = np.load(S.OUT / "none" / "det" / f"{s}.npz")
        row = dict(stem=s, **fn[s])
        for tag, d in (("fresh_frozen_runner", ref / "h29_h35sb"), ("records_det", S.DEFAULT_DET / "h29_h35sb")):
            z = np.load(d / f"{s}.npz")
            for k in ("illum", "material", "w_illum"):
                eq = bool(np.array_equal(mine[k], z[k])) and mine[k].dtype == z[k].dtype
                row[f"{tag}_{k}"] = eq
        row["n_illum_px"] = int(mine["illum"].sum())
        row["n_material_px"] = int(mine["material"].sum())
        ok &= all(v for k, v in row.items() if isinstance(v, bool))
        rows.append(row)
        print(row, flush=True)
    res = dict(at=dt.datetime.now().isoformat(timespec="seconds"), ok=ok, frozen_manifests=man, rows=rows,
               code={p: S.sha(C.CODEBASE / p) for p in CODE})
    (S.OUT / "parity.json").write_text(json.dumps(res, indent=1))
    print("PARITY", "OK" if ok else "FAILED")
    if not ok:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--arm", required=True)
    r.add_argument("--stems", nargs="+", default=S.DEV_STEMS)
    r.add_argument("--workers", type=int, default=6)
    p = sub.add_parser("parity")
    p.add_argument("--workers", type=int, default=6)
    pc = sub.add_parser("parity-coarse")
    pc.add_argument("--workers", type=int, default=6)
    sub.add_parser("list")
    a = ap.parse_args()
    if a.cmd == "run":
        run_arm(a.arm, a.stems, a.workers)
    elif a.cmd == "parity":
        cmd_parity(a)
    elif a.cmd == "parity-coarse":
        cmd_parity_coarse(a)
    else:
        print(sorted(ARMS), sorted(x.stem for x in (S.OUT / "arms").glob("*.json")) if (S.OUT / "arms").exists() else [])


if __name__ == "__main__":
    main()
