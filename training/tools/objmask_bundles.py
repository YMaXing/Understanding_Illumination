#!/usr/bin/env python3
"""Pipeline study, secondary arm c_fuse_q02_step_objmask (owner's decision 3, DECISIONS c00e37b; METRICS.md section of the
same name): the rigid-object add-on of codebase-report 2b49f74 / 03deec0, ported to c_fuse_q02_step's bundle. grade env:

    training/grade.sh tools/objmask_bundles.py build  --stems S ...    # bundles for stems with rigid instances; plan
    training/grade.sh tools/objmask_bundles.py check  --stems S ...    # port check (owner): locality + add-on off = base
    training/grade.sh tools/objmask_bundles.py cfg3cmp                 # information: port on cfg3 vs committed matoff w6

The committed functions are imported from codebase-report (file SHA-256 checked): objmask_jobs.instance_map / split,
objmask_segments.classify / step_map. Per image:
  rigid instances: the SAM 3 masks' instances with label in RIGID, score >= 0.5; instance_map(t 0.5, shift 0) over those
                   only (overlap -> highest score); no exclusion
  regions:         split(group_ids of the base bundle, rigid instance map) (pieces < 50 px stay with the parent)
  w:               on the band (nearest rigid outline pixel lit-side, within 6 px; classify with valid = not sky / not
                   saturated, step nodes = step_map(bundle), mI = channel mean of the grader's log I) w = clip(w_geom_term,
                   0.05, 1); elsewhere unchanged
  lam:             float32 (H, W), 0.5 inside a rigid instance, 1 elsewhere (the per-pixel material weight)
The bundle is the base bundle with group_ids and w replaced and the key lam added; meta.pipeline_study records the add-on;
the content hash is recomputed (bundle_reader.content_hash). Images without a rigid instance get no bundle (they reuse
c_fuse_q02_step's solves).
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_eval as PE  # noqa: E402

CM = PE.CM
P = PE.PROJECT
SHARED = PE.SHARED
RA = PP.REPO / "illumination_edge" / "report_assets"
PINS = {"objmask_jobs.py": "725a9b14797b27d1", "objmask_segments.py": "7d933c8c419ea635", "mt_common.py": "3585fa02d4283f83"}
BASE = "c_fuse_q02_step.g_none.r_frozen"
ARM = "c_fuse_q02_step_objmask.g_none.r_frozen"
RIGID = ("car", "truck", "van", "trash can", "fire hydrant", "bench")
T, SHIFT, BAND, LAM_IN = 0.5, 0, 6, 0.5
MASK_TRAIN = SHARED / "objmask" / "masks" / "sam3"
MASK_VAL = PP.root("report_assets") / "review" / "material_term" / "objmask" / "masks" / "sam3"
VAL19_SHA = CM.CODEBASE / "training" / "pipeline_study_sha" / "objmask_val19.sha256"
CANON_CFG3 = PP.legacy("codebase") / "training" / "outputs" / "phase7m" / "M" / "batch_cfg3"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def committed():
    for f, h in PINS.items():
        if sha(RA / f)[:16] != h:
            raise SystemExit(f"{f}: SHA-256 differs from codebase-report 2b49f74's")
    if str(RA) not in sys.path:
        sys.path.insert(0, str(RA))
    import objmask_jobs as OJ
    import objmask_segments as SG
    return OJ, SG


def masks_of(stem):
    st = CM.split_table()[stem]["split"]
    if st == "val":
        f = MASK_VAL / f"{stem}.npz"
        want = {l.split()[1].lstrip("*"): l.split()[0] for l in VAL19_SHA.read_text().splitlines()}
        if want.get(f"{stem}.npz") != sha(f):
            raise SystemExit(f"{stem}: val mask file differs from objmask_val19.sha256")
    elif st == "train":
        f = MASK_TRAIN / f"{stem}.npz"
    else:
        raise SystemExit(f"{stem}: not a train / val image")
    if not f.exists():
        raise SystemExit(f"{stem}: no SAM 3 mask file {f}")
    z = np.load(f, allow_pickle=False)
    return dict(masks=z["masks"].astype(bool), scores=z["scores"], labels=[str(x) for x in z["labels"]], file=str(f), sha=sha(f))


def rigid_map(OJ, M, labels_ok=RIGID, excl=()):
    keep = [k for k in range(len(M["scores"])) if M["labels"][k] in labels_ok]
    drop = {k for k in range(len(M["scores"])) if k not in keep} | set(excl)
    inst = OJ.instance_map(M["masks"], M["scores"], T, SHIFT, drop)
    rigid = [int(k) for k in np.unique(inst) if k >= 0 and M["labels"][k] in labels_ok]
    return inst, rigid


def addon(OJ, SG, b, inst, rigid, mI):
    from scipy import ndimage as ndi
    w, wg = b["w"], b["w_geom_term"]
    reg = OJ.split(b["group_ids"].astype(np.int64), inst)[0].astype(np.int32)
    valid = ~(b["region/mask/sky"].astype(bool) | b["region/mask/saturated"].astype(bool))
    st = SG.step_map(b)
    lit_ol = np.zeros(w.shape, bool)
    all_ol = np.zeros(w.shape, bool)
    for k in rigid:
        C = SG.classify(inst == k, mI, valid, st)
        lit_ol |= C["ol"] & ~C["shadow"]
        all_ol |= C["ol"]
    d_all, (nr, nc) = ndi.distance_transform_edt(~all_ol, return_indices=True)
    band = lit_ol[nr, nc] & (d_all <= BAND)
    w6 = np.where(band, np.clip(wg, 0.05, 1.0), w).astype(w.dtype)
    inside = np.isin(inst, rigid)
    lam = np.where(inside, np.float32(LAM_IN), np.float32(1.0)).astype(np.float32)
    return reg, w6, lam, dict(band_px=int(band.sum()), inside_px=int(inside.sum()), w_changed_px=int((w6 != w).sum()))


def load_base(stem, bid=BASE):
    d = SHARED / "bundles" / bid
    meta = json.loads((d / f"{stem}.json").read_text())
    with np.load(d / f"{stem}.npz", allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    return arrays, meta


def br():
    spec = importlib.util.spec_from_file_location("bundle_reader", CM.CODEBASE / "edge_pipeline" / "edge_pipeline" / "bundle_reader.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def mean_logI(stem, shape):
    lI = CM.log_I(stem)
    if lI.shape[:2] != tuple(shape):
        raise SystemExit(f"{stem}: log I shape {lI.shape} differs from the bundle's {shape}")
    return np.asarray(lI, np.float64).mean(-1)


def make(stem, enable=True):
    """(arrays, meta, info) of the objmask bundle; enable=False runs the same path with the add-on off."""
    OJ, SG = committed()
    BRm = br()
    arrays, meta = load_base(stem)
    if BRm.content_hash(arrays, meta) != meta["content_hash"]:
        raise SystemExit(f"{stem}: base bundle content hash")
    base_hash = meta["content_hash"]
    M = masks_of(stem)
    inst, rigid = rigid_map(OJ, M)
    info = dict(stem=stem, mask_file=M["file"], mask_sha256=M["sha"], rigid_instances=len(rigid),
                rigid_labels=sorted({M["labels"][k] for k in rigid}), base_content_hash=base_hash)
    if not enable or not rigid:
        return arrays, meta, dict(info, addon="off" if not enable else "no rigid instance")
    mI = mean_logI(stem, arrays["w"].shape)
    reg, w6, lam, a = addon(OJ, SG, arrays, inst, rigid, mI)
    arrays = dict(arrays)
    arrays["group_ids"], arrays["w"], arrays["lam"] = reg, w6, lam
    meta = json.loads(json.dumps(meta))
    meta["pipeline_study"] = dict(meta["pipeline_study"], bundle_id=ARM, arm="c_fuse_q02_step_objmask",
                                  objmask=dict(info, **a, rigid=list(RIGID), t=T, shift=SHIFT, band_width_px=BAND, lam_in=LAM_IN,
                                               base_bundle=BASE, committed=PINS, builder=sha(Path(__file__)),
                                               decisions="c00e37b"))
    meta["content_hash"] = BRm.content_hash(arrays, meta)
    return arrays, meta, dict(info, **a, addon="on")


def cmd_build(a):
    BRm = br()
    dest = SHARED / "bundles" / ARM
    plan = {}
    for s in a.stems:
        arrays, meta, info = make(s)
        if info["addon"] != "on":
            plan[s] = dict(info, source=f"reuse {BASE} solve")
            continue
        dest.mkdir(parents=True, exist_ok=True)
        meta["created"] = dt.datetime.now().isoformat(timespec="seconds")
        tmp = dest / f".{s}.tmp.npz"
        np.savez_compressed(tmp, **arrays)
        tmp.replace(dest / f"{s}.npz")
        (dest / f"{s}.json").write_text(json.dumps(meta, indent=1))
        b = BRm.read_bundle(dest, s)
        if not (np.array_equal(b["w"], arrays["w"]) and np.array_equal(b["group_ids"], arrays["group_ids"])):
            raise SystemExit(f"{s}: read-back differs")
        plan[s] = dict(info, source="job", content_hash=meta["content_hash"], npz_sha256=sha(dest / f"{s}.npz"))
    out = SHARED / "objmask" / "plan.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    old.update(plan)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(old, indent=1))
    print(json.dumps({s: {k: v for k, v in p.items() if k in ("rigid_instances", "rigid_labels", "band_px", "inside_px", "source")} for s, p in plan.items()}, indent=1))


def cmd_check(a):
    from scipy import ndimage as ndi
    OJ, SG = committed()
    res = {}
    for s in a.stems:
        base, bmeta = load_base(s)
        off, offmeta, _ = make(s, enable=False)
        r = dict(addon_off_bit_identical=bool(set(off) == set(base) and all(np.array_equal(off[k], base[k]) for k in base)
                                              and offmeta["content_hash"] == bmeta["content_hash"]))
        on, onmeta, info = make(s, enable=True)
        r.update(rigid_instances=info["rigid_instances"])
        if info["addon"] == "on":
            M = masks_of(s)
            inst, rigid = rigid_map(OJ, M)
            near = ndi.distance_transform_edt(~np.isin(inst, rigid)) <= BAND
            chg_w = on["w"] != base["w"]
            chg_g = on["group_ids"] != base["group_ids"]
            chg_l = on["lam"] != 1
            others = sorted(k for k in base if k not in ("w", "group_ids") and not np.array_equal(on[k], base[k]))
            r.update(w_changed=int(chg_w.sum()), w_changed_outside=int((chg_w & ~near).sum()),
                     regions_changed=int(chg_g.sum()), regions_changed_outside=int((chg_g & ~near).sum()),
                     lam_changed=int(chg_l.sum()), lam_changed_outside=int((chg_l & ~near).sum()),
                     other_arrays_changed=others, extra_keys=sorted(set(on) - set(base)),
                     local=bool(not (chg_w & ~near).any() and not (chg_g & ~near).any() and not (chg_l & ~near).any() and not others))
        res[s] = r
    print(json.dumps(res, indent=1))
    p = SHARED / "objmask" / "port_check.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(p.read_text()) if p.exists() else {}
    old.update(res)
    p.write_text(json.dumps(old, indent=1))


def cmd_cfg3cmp(a):
    """Information: the port on configuration 3's canonical bundle with 2b49f74's nine-prompt split (094 instance 2
    excluded, as committed) against the committed matoff w6 and split regions."""
    OJ, SG = committed()
    W = PP.root("report_assets") / "review" / "material_term" / "objmask"
    plan = json.loads((W / "combo_full" / "work" / "plan.json").read_text())
    out = {}
    for s, p in plan.items():
        if p.get("source") != "job":
            continue
        z = np.load(W / "combo_full" / "work" / f"{s}_matoff.npz")
        cb = CANON_CFG3 / s / "bundle" / f"{s}.npz"
        with np.load(cb, allow_pickle=False) as bz:
            b = {k: bz[k] for k in bz.files}
        M = masks_of(s)
        excl = {2} if s == "acharya_mrudula_094" else set()
        inst_all = OJ.instance_map(M["masks"], M["scores"], T, SHIFT, excl)
        rigid = [int(k) for k in np.unique(inst_all) if k >= 0 and M["labels"][k] in RIGID]
        mI = mean_logI(s, b["w"].shape)
        reg, w6, lam, info = addon(OJ, SG, b, inst_all, rigid, mI)
        out[s] = dict(regions_equal=bool(np.array_equal(reg, z["regions"])), w_equal=bool(np.array_equal(w6, z["w"])),
                      w_px_differ=int((w6 != z["w"]).sum()), band_px=info["band_px"])
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("build", "check", "cfg3cmp"))
    ap.add_argument("--stems", nargs="*", default=[])
    a = ap.parse_args()
    for s in a.stems:
        CM.assert_allowed(s)
    dict(build=cmd_build, check=cmd_check, cfg3cmp=cmd_cfg3cmp)[a.cmd](a)


if __name__ == "__main__":
    main()
