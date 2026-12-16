#!/usr/bin/env python3
"""Export-only: the working default's intermediate fields (edge_pipeline evidence), per image.

    illumination_edge/run.sh export_fields.py run [--sets dev heldout glossy glossy_confirm] [--stems S ...] [--workers 6]
    illumination_edge/run.sh export_fields.py paths --set NAME --stems S ... --img-dir I --isd-dir D --raw-dir R \
        --geom-dir G --step-dir P --out O [--workers 6]       # explicit folders (Phase 4b: the 38 fresh images)

Approved 2026-11-26 (DECISIONS.md, edge_pipeline Phase 0 rulings). This module changes no detector. It reruns the frozen
working default (frozen/h29_h35sb, glossy_h35sb.run_image) and recomputes its stages through the frozen modules' public
functions, saving what they compute internally. It refuses to start if any file in frozen/h29_h35sb/MANIFEST.json
changed, or if the copied release_sb block below no longer matches its recorded source hash. Images in the network test
split (metrics/splits/split100.json) are refused.

Per image: <out>/<stem>.npz (arrays below) and <stem>.json (gate results, input and code SHA-256s).
  step   scale (uint8: sigma of origin, from the step probe's per-scale accepted masks replayed with the detector's
         fine-to-coarse fill-in), abs_s2 / abs_s4 / abs_s8 (float32 maps: importance.pixel_s at every pixel = |L_sigma
         difference 2 sigma either side along the L_sigma gradient|), dlogrgb4 (float32 (H, W, 3): the same sampling on
         each sigma-4 smoothed log channel (dperp.defs.channel_logs), bright side minus dark side)
  mat    fine_D, fine_theta (material_edges.boundary_strength, fine pass), fine_Dmu, fine_Dtex (walkthrough.
         strength_components, the existing mirror; its D must equal fine_D), coarse_D (detect's coarse_strength),
         coarse_Dmu, coarse_Dtex (mirror, upsampled as detect), fine_nms, coarse_edges, coarse_support, h29_skip
         (H29 pixels outside the coarse support), edges_sm (detect edges), edges_h29 (candidates_v2.material_h29)
  h35    cand, surface (int32, -1 off-candidate), S / S_bound (per surface), D_S, cos (NaN off-candidate; cos also NaN
         where S = 0, where the frozen rule does not evaluate it), released (rule: S > 0, D(S) < 2, cos >= 0.5),
         dropped_short (H29 pixels removed by the < 10 px piece drop after release), material_final, illum_final
  geom   surfaces (make_benchmark.geom_regions of geom_v1_1 w, 0.005)
Gate per image (in <stem>.json, all must be true): illum_final and material_final equal glossy_h35sb.run_image's
h29_h35sb output bit for bit; the copied release equals glossy_h35sb.release_sb; the mirror's fine D equals
boundary_strength's; the replayed step fill-in equals the raw mask; the rebuilt H29 stages equal material_h29.

Versioned detector configuration (owner, 2026-12-12; DECISIONS.md "Export gate: versioned detector configuration").
Every export records detector_config = {id, params, param_hash} in its json. Without --detector-config the configuration
is the frozen one (id frozen_h29_h35sb, the material detector's cone factor alpha 0.06): the code path and the gate are
exactly as before (bit-equality with glossy_h35sb.run_image). With --detector-config FILE (json: id, params {alpha},
reference {masks_dir, manifest, manifest_sha256}) the material detector runs with that alpha through the same public
functions, H35-SB and the subtraction stay frozen, and the gate compares the H29 / released material / illumination with
the masks registered for that configuration (<masks_dir>/<stem>.npz keys m29, m1, illum), whose SHA-256 must appear in
the registered manifest, itself pinned by manifest_sha256. A configuration identical to the frozen one is refused (use
the default), and so is one whose subtraction is not the frozen 2 px. Registered variants (material_variants.py:
texture-normaliser cap, H29 skip threshold, corroborated weak colour; 2026-12-12) build the material fields through
material_variants.export_material_fields.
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
from scipy import ndimage as ndi

import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import common as C

HERE = Path(__file__).resolve().parent
OUT = C.OUT / "export_fields"
SPLIT = C.CODEBASE / "metrics" / "splits" / "split100.json"
STEP_CACHE = C.OUT / "walkthrough" / "cache" / "step"
VERSION = "1.0"
SIGMAS = (2.0, 4.0, 8.0)
# The copied block: glossy_h35sb.release_sb, lines 57-72 of the file below (frozen/h29_h35sb/MANIFEST.json).
COPY_SOURCE = dict(file="illumination_edge/glossy_h35sb.py", function="release_sb", lines=[57, 72],
                   file_sha256="62f821baa034df82e663f9aa21b002a7c9c54855a9c055d232e024fb38dab0cf",
                   block_sha256="c24986b807dc1ae5320a777c096dc01886ca0f0db0d951bb442ce21e7d1d908d")


FROZEN_ALPHA = 0.06
FROZEN_CONFIG = dict(id="frozen_h29_h35sb", params=dict(alpha=FROZEN_ALPHA), reference=dict(kind="glossy_h35sb.run_image"))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def param_hash(params):
    return hashlib.sha256(json.dumps(params, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_detector_config(path):
    """FROZEN_CONFIG if path is None; else the registered configuration, checked (it is not identical to the frozen one; it
    uses the frozen 2 px subtraction; the reference manifest's SHA-256 equals the registered one)."""
    if path is None:
        return dict(FROZEN_CONFIG, param_hash=param_hash(FROZEN_CONFIG["params"]))
    cfg = json.loads(Path(path).read_text())
    prm = dict(cfg["params"])
    sub = prm.pop("subtract", {"kind": "isotropic", "tol": 2})
    if sub != {"kind": "isotropic", "tol": 2}:
        raise SystemExit("export_fields applies the frozen 2 px subtraction: register the variant's masks with it")
    if prm.get("tex") == "now":
        prm.pop("tex")
    if prm == FROZEN_CONFIG["params"]:
        raise SystemExit("a detector configuration identical to the frozen one must use the default (frozen) gate")
    ref = dict(cfg["reference"])
    for k in ("masks_dir", "manifest"):          # "{codebase-x}/..." references (project_paths.resolve_ref); absolute paths still work
        if k in ref:
            ref[k] = str(PP.resolve_ref(ref[k]))
    cfg = dict(cfg, reference=ref)
    if sha(ref["manifest"]) != ref["manifest_sha256"]:
        raise SystemExit(f"{ref['manifest']}: SHA-256 differs from the registered manifest_sha256")
    return dict(cfg, kind="registered", param_hash=param_hash(cfg["params"]))


def registered_masks(dcfg, stem):
    """The configuration's registered m29 / m1 / illum for stem; the file's SHA-256 must be listed in the manifest."""
    ref = dcfg["reference"]
    p = Path(ref["masks_dir"]) / f"{stem}.npz"
    listed = {}
    for line in Path(ref["manifest"]).read_text().splitlines():
        h, _, name = line.partition("  ")
        listed[name.strip()] = h
    key = f"./{Path(ref['masks_dir']).name}/{stem}.npz"
    if listed.get(key) != sha(p):
        raise SystemExit(f"{p}: not the registered file (manifest entry {key})")
    z = np.load(p)
    return z["m29"].astype(bool), z["m1"].astype(bool), z["illum"].astype(bool)


def check_copy_source():
    p = C.CODEBASE / COPY_SOURCE["file"]
    lines = p.read_text().splitlines(keepends=True)
    a, b = COPY_SOURCE["lines"]
    blk = hashlib.sha256("".join(lines[a - 1:b]).encode()).hexdigest()
    if sha(p) != COPY_SOURCE["file_sha256"] or blk != COPY_SOURCE["block_sha256"]:
        raise SystemExit(f"{COPY_SOURCE['file']} changed: the release_sb copy in export_fields.py must be re-derived")


def test_split_stems():
    t = json.loads(SPLIT.read_text())["images"]
    t = {r["stem"]: r for r in t} if isinstance(t, list) else t
    return {s for s, r in t.items() if r["split"] == "test"}


# ---------------------------------------------------------------- COPY of glossy_h35sb.release_sb (see COPY_SOURCE)
def release_sb_fields(P, surf):
    """glossy_h35sb.release_sb (file SHA-256 62f821ba..., block lines 57-72 SHA-256 c24986b8...), copied line for line
    and extended only to return what it computes: per surface S and the bound smax; per pixel D(S) and the cosine.
    Return (rel, S[surface], bound[surface], D_S[pixel], cos[pixel]); rel must equal release_sb(P, surf)."""
    import glossy_h35sb as GS
    import walkthrough_h35 as WH
    PARAMS = GS.PARAMS
    rel = np.zeros(len(surf), bool)
    ns = int(surf.max()) + 1 if len(surf) else 0
    S_out, B_out = np.full(ns, np.nan, np.float32), np.full(ns, np.nan, np.float32)
    D_out, c_out = np.full(len(surf), np.nan, np.float32), np.full(len(surf), np.nan, np.float32)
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
            cs = WH._cos_rows(P, idx, np.broadcast_to(Svec, (len(idx), 3)))       # (copy: computed once, kept)
            ok &= cs >= WH.COS
            c_out[idx] = cs
        rel[idx] = ok
        S_out[s_], B_out[s_], D_out[idx] = Sk[k], smax, Dk
    return rel, S_out, B_out, D_out, c_out
# ---------------------------------------------------------------- end of copy


def step_fields(img, raw, probe):
    import dperp.defs as DF
    import importance as IM
    H, W = raw.shape
    unpack = lambda k: np.unpackbits(probe[k])[:H * W].reshape(H, W).astype(bool)
    kept = np.zeros((H, W), bool)
    scale = np.zeros((H, W), np.uint8)
    for s in probe["sigmas"]:                    # the detector's fill-in (edges/step_edges.py), replayed
        acc = unpack(f"acc_{s:g}")
        sel = acc.copy()
        if kept.any():
            sel &= ndi.distance_transform_edt(~kept) > s
        kept |= sel
        scale[sel] = int(s)
    out = dict(scale=scale)
    rows, cols = np.mgrid[0:H, 0:W]
    rows, cols = rows.ravel(), cols.ravel()
    L = IM.lum(img)
    for s in SIGMAS:
        out[f"abs_s{int(s)}"] = IM.pixel_s(IM.smooth(L, s), rows, cols, s).reshape(H, W)
    Ls4 = IM.smooth(L, 4.0)
    gy, gx = np.gradient(Ls4)                    # pixel_s's normal and sampling, per log channel
    nn = np.maximum(np.hypot(gx, gy), 1e-12)
    nx, ny = (gx / nn).ravel(), (gy / nn).ravel()
    d = 2 * 4.0
    Lc = DF.channel_logs(img, 4.0)
    dl = np.zeros((H, W, 3), np.float32)
    for c in range(3):
        a = ndi.map_coordinates(Lc[c], [rows + d * ny, cols + d * nx], order=1, mode="nearest")
        b = ndi.map_coordinates(Lc[c], [rows - d * ny, cols - d * nx], order=1, mode="nearest")
        dl[..., c] = (a - b).reshape(H, W)
    out["dlogrgb4"] = dl
    checks = dict(fillin_equals_raw=bool(np.array_equal(kept, raw)), probe_kept_equals_raw=bool(np.array_equal(unpack("kept"), raw)),
                  raw_without_scale=int((raw & (scale == 0)).sum()))
    return out, checks


def material_fields(img, isd, alpha=FROZEN_ALPHA, variant=None, stem=None, geom_p=None):
    if variant is not None:
        import material_variants as MV
        if MV.is_variant(variant):            # registered variant (tex cap / skip_tau / corr): material_variants' path
            return MV.export_material_fields(img, isd, stem, geom_p, variant)
    import candidates_v2 as CV
    import walkthrough as WK
    ME = C.ME
    H, W = img.shape[:2]
    frozen = alpha == FROZEN_ALPHA
    noise = ME.estimate_noise(img)
    fine = ME.boundary_strength(img, isd, 4.0, 8, alpha, 0.03, guard=1.5, noise=noise)
    r = ME.detect(img, isd) if frozen else ME.detect(img, isd, alpha=alpha)
    if frozen:
        mat29, mat0 = CV.material_h29(img, isd)
    fD, fmu, ftex, _ = WK.strength_components(img, isd, 4.0, 8, alpha, 0.03, 1.5, noise)
    small = cv2.resize(img.astype(np.float32), (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    small_isd = cv2.resize(isd.astype(np.float32), (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    cD, cmu, ctex, _ = WK.strength_components(small, small_isd, 6.0, 8, alpha, 0.03, 1.0, [(g / 4, r2 / 4) for g, r2 in noise])
    up = lambda x: cv2.resize(x.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    support = cv2.dilate(r["coarse_edges"].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    S, T = fine["strength"], fine["theta"]
    rr, cc = np.mgrid[0:H, 0:W].astype(np.float32)
    a = ndi.map_coordinates(S, [rr + np.sin(T), cc + np.cos(T)], order=1, mode="nearest")
    b = ndi.map_coordinates(S, [rr - np.sin(T), cc - np.cos(T)], order=1, mode="nearest")
    fnms = (S * ((S >= a) & (S >= b))) > CV.PARAMS["lo"]
    f16 = r["fine_strength"].astype(np.float16).astype(np.float32)
    pre = fnms & (support | (f16 >= CV.PARAMS["h29_fine_skip"]))
    lab, n = ndi.label(pre, structure=np.ones((3, 3)))
    ln = np.bincount(lab.ravel(), minlength=n + 1)
    ln[0] = 0
    rebuilt29 = pre & (ln >= CV.PARAMS["min_len"])[lab]
    if not frozen:                      # material_h29 has alpha 0.06 built in: its stages are the ones rebuilt above
        mat29, mat0 = rebuilt29, r["edges"]
    out = dict(fine_D=S.astype(np.float32), fine_theta=T.astype(np.float32), fine_Dmu=fmu, fine_Dtex=ftex,
               coarse_D=r["coarse_strength"].astype(np.float32), coarse_Dmu=up(cmu), coarse_Dtex=up(ctex),
               fine_nms=fnms, coarse_edges=r["coarse_edges"].astype(bool), coarse_support=support,
               h29_skip=mat29 & ~support, edges_sm=mat0.astype(bool), edges_h29=mat29.astype(bool))
    checks = dict(mirror_fine_D_equals_strength=bool(np.array_equal(fD, S)),
                  mirror_fine_D_max_abs_diff=float(np.abs(fD.astype(np.float64) - S).max()),
                  mirror_coarse_D_equals_detect=bool(np.array_equal(up(cD), r["coarse_strength"])),
                  mirror_coarse_D_max_abs_diff=float(np.abs(up(cD).astype(np.float64) - r["coarse_strength"]).max()),
                  fine_strength_equals_detect=bool(np.array_equal(S, r["fine_strength"])),
                  edges_sm_equals_detect=bool(np.array_equal(mat0, r["edges"])),
                  rebuilt_h29_equals_material_h29=bool(np.array_equal(rebuilt29, mat29)))
    return out, checks, mat29


def h35_fields(img, isd, raw, mat29, gw):
    import glossy_h35sb as GS
    import major_edges as MJ
    import make_benchmark as MB
    import walkthrough_h35 as WH
    H, W = raw.shape
    regions = MB.geom_regions(gw)
    cand = mat29 & (C.dist_to(raw) <= GS.PARAMS["candidates_px"])
    rr, cc, rec = MJ.me_stats(img, isd, cand)
    P = WH.prep(rec)
    surf, _ = WH.surfaces(P, regions, rr, cc)
    rel, S_s, B_s, D_px, c_px = release_sb_fields(P, surf)
    rel_frozen = GS.release_sb(P, surf)
    m1 = WH.released_material(mat29, rr, cc, rel)
    il = raw & ~(C.dist_to(m1) <= GS.PARAMS["remove_px"])
    full = lambda fill, dt_: np.full((H, W), fill, dt_)
    surface, Dm, cm, relm = full(-1, np.int32), full(np.nan, np.float32), full(np.nan, np.float32), full(False, bool)
    surface[rr, cc], Dm[rr, cc], cm[rr, cc], relm[rr, cc] = surf, D_px, c_px, rel
    out = dict(cand=cand, surface=surface, S=S_s, S_bound=B_s, D_S=Dm, cos=cm, released=relm,
               dropped_short=mat29 & ~m1 & ~relm, material_final=m1, illum_final=il, surfaces=regions.astype(np.int16))
    checks = dict(copy_release_equals_frozen=bool(np.array_equal(rel, rel_frozen)),
                  cand_equals_me_stats_pixels=bool(np.array_equal(np.flatnonzero(cand.ravel()), rr.astype(np.int64) * W + cc)),
                  released_subset_of_h29=bool(not (relm & ~mat29).any()),
                  n_cand=int(cand.sum()), n_released=int(relm.sum()), n_dropped_short=int(out["dropped_short"].sum()),
                  n_surfaces=int(len(S_s)))
    return out, checks


def _one(job):
    cv2.setNumThreads(1)
    import glossy_h35sb as GS
    setname, stem, img_p, isd_p, raw_p, geom_p, out = job[:7]
    step_dir = Path(job[7]) if len(job) > 7 and job[7] else STEP_CACHE
    img = C.load_rgb(img_p)
    isd = cv2.imread(str(isd_p), cv2.IMREAD_UNCHANGED)
    raw = np.load(raw_p)["illum"].astype(bool)
    gw = np.load(geom_p)["w"].astype(np.float32)
    probe_p = step_dir / f"{stem}_step.npz"
    probe = np.load(probe_p)
    dcfg = job[8] if len(job) > 8 and job[8] else load_detector_config(None)
    frozen = dcfg["id"] == FROZEN_CONFIG["id"]
    if frozen:
        ref = GS.run_image(img, isd, raw, gw)
        il_ref, m_ref, _ = ref["h29_h35sb"]
        m29_ref = ref["h29"][1]
    else:
        m29_ref, m_ref, il_ref = registered_masks(dcfg, stem)
    st_, st_chk = step_fields(img, raw, probe)
    mt_, mt_chk, mat29 = material_fields(img, isd, float(dcfg["params"]["alpha"]), None if frozen else dcfg["params"], stem, geom_p)
    h_, h_chk = h35_fields(img, isd, raw, mat29, gw)
    sfx = "run_image" if frozen else "registered"
    gate = {f"illum_equals_{sfx}": bool(np.array_equal(h_["illum_final"], il_ref)),
            f"material_equals_{sfx}": bool(np.array_equal(h_["material_final"], m_ref)),
            f"h29_equals_{sfx}": bool(np.array_equal(mat29, m29_ref)),
            **{k: v for k, v in {**st_chk, **mt_chk, **h_chk}.items() if isinstance(v, bool)}}
    gate["raw_without_scale_zero"] = st_chk["raw_without_scale"] == 0
    arrays = {f"step.{k}": v for k, v in st_.items()} | {f"mat.{k}": v for k, v in mt_.items()} | \
             {(f"geom.{k}" if k == "surfaces" else f"h35.{k}"): v for k, v in h_.items()}
    Path(out).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(out) / f"{stem}.npz", **arrays)
    info = dict(set=setname, stem=stem, version=VERSION, gate=gate, gate_pass=all(gate.values()),
                counts={k: v for k, v in {**st_chk, **mt_chk, **h_chk}.items() if not isinstance(v, bool)},
                inputs=dict(image=sha(img_p), isd=sha(isd_p), raw=sha(raw_p), geom=sha(geom_p), step_probe=sha(probe_p)),
                input_paths=dict(image=str(img_p), isd=str(isd_p), raw=str(raw_p), geom=str(geom_p), step_probe=str(probe_p)),
                code={p: sha(C.CODEBASE / p) for p in ("illumination_edge/export_fields.py", "illumination_edge/walkthrough.py",
                                                       "illumination_edge/importance.py", "illumination_edge/dperp/defs.py")},
                copy_source=COPY_SOURCE, npz_sha256=sha(Path(out) / f"{stem}.npz"),
                detector_config=dict(id=dcfg["id"], params=dcfg["params"], param_hash=dcfg["param_hash"], reference=dcfg["reference"]))
    (Path(out) / f"{stem}.json").write_text(json.dumps(info, indent=1))
    return stem, info["gate_pass"], [k for k, v in gate.items() if not v]


def cmd_run(a):
    import failure_review as FR
    import glossy_h35sb as GS
    GS.check_frozen()
    check_copy_source()
    excl = test_split_stems()
    if a.cmd == "paths":
        # owner-approved narrow test override (DECISIONS 2026-12-13): explicit stems only, image-only; the admission
        # installs this process's annotation refusal. Without the token every test stem is refused as before.
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "_test_override", Path(__file__).resolve().parents[1] / "edge_pipeline" / "edge_pipeline" / "test_override.py")
        TO = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(TO)
        excl = [s for s in excl if not TO.admits(s)]
    jobs = []
    if a.cmd == "paths":
        bad_req = [s for s in a.stems if s in excl]
        if bad_req:
            raise SystemExit(f"refused (network test split): {bad_req}")
        jobs = [(a.set, s, Path(a.img_dir) / f"{s}.tif", Path(a.isd_dir) / f"{s}_isd.tiff", Path(a.raw_dir) / f"{s}.npz",
                 Path(a.geom_dir) / f"{s}.npz", str(a.out), str(a.step_dir)) for s in a.stems]
    for name in (a.sets if a.cmd == "run" else []):
        cfg = FR.set_config(name)
        for s in cfg["stems"]:
            if s in excl:
                continue                               # network test split: never read (ruling 5)
            if a.stems and s not in a.stems:
                continue
            jobs.append((name, s, cfg["img"][s], cfg["isd"][s], Path(cfg["raw"]) / f"{s}.npz", Path(cfg["geom"]) / f"{s}.npz", str(a.out)))
    bad_req = [s for s in (a.stems or []) if s in excl]
    if bad_req:
        raise SystemExit(f"refused (network test split): {bad_req}")
    dcfg = load_detector_config(a.detector_config)
    jobs = [tuple(j) + (None,) * (8 - len(j)) + (dcfg,) for j in jobs]
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_one, jobs))
    for s, ok, bad in res:
        print(s, "gate PASS" if ok else f"gate FAIL {bad}", flush=True)
    log = dict(at=dt.datetime.now().isoformat(timespec="seconds"), version=VERSION, n=len(res), n_pass=sum(ok for _, ok, _ in res),
               stems=[s for s, _, _ in res], manifest_sha256=sha(HERE / "frozen" / "h29_h35sb" / "MANIFEST.json"),
               detector_config=dict(id=dcfg["id"], param_hash=dcfg["param_hash"]))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "run_log.json").write_text(json.dumps(log, indent=1))
    if log["n_pass"] != log["n"]:
        raise SystemExit("export_fields gate failed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--sets", nargs="+", default=["dev", "heldout", "glossy", "glossy_confirm"])
    r.add_argument("--stems", nargs="+")
    r.add_argument("--out", default=str(OUT))
    r.add_argument("--workers", type=int, default=6)
    q = sub.add_parser("paths", help="explicit input folders (images not in the four set_config sets)")
    q.add_argument("--set", required=True)
    q.add_argument("--stems", nargs="+", required=True)
    for k in ("img-dir", "isd-dir", "raw-dir", "geom-dir", "step-dir"):
        q.add_argument(f"--{k}", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--workers", type=int, default=6)
    for sp in (r, q):
        sp.add_argument("--detector-config", default=None,
                        help="registered detector configuration json (default: the frozen detector and its gate)")
    a = ap.parse_args()
    {"run": cmd_run, "paths": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
