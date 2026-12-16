#!/usr/bin/env python3
"""Pipeline study, Stage 0: loss-input bundles for the GPU session (METRICS.md "Pipeline study, Stage 0"). Metrics env:

    edge_pipeline/run.sh tools/pipeline_bundles.py imagesets                 # the registered screening and panel sets
    edge_pipeline/run.sh tools/pipeline_bundles.py geomcheck [--workers 8]   # the upsampling check (label-free)
    edge_pipeline/run.sh tools/pipeline_bundles.py build --set screen12 --arms ... --geoms none --regs frozen [--workers 8]
    edge_pipeline/run.sh tools/pipeline_bundles.py ready --set screen12 --arms ... --geoms none --regs frozen

Shared folder <Project>/pipeline_study/: bundles/<bundle id>/<stem>.npz + .json (bundle_reader schema 0.4, content hash
recomputed, env hash = edge_pipeline/env.lock), manifests/<bundle id>__<set>.json (SHA-256 of every file),
ready/<bundle id>__<set>.json (the manifest's SHA-256; written only after every bundle was read back).
Bundle id = <arm>.g_<geometry>.r_<regions>, e.g. a_cfg3.g_none.r_frozen (= configuration 3).

Every bundle is the canonical configuration-3 bundle (../codebase/training/outputs/phase7m/M/e2e_cfg3/<stem>/bundle) with
  w, w_illum_term, w_geom_term   from the arm's R through configuration 3's shaping and the geometry variant
                                 (weight_export.shape: w = clip(min(1 - 0.95 R, T_geom), 0.05, 1));
  group_ids, region/*, meta region / groups   from the region variant;
  meta pipeline_study            the arm's weight record (id, params, param_hash), the R file, geometry and region
                                 sources with their SHA-256, the base bundle's content hash;
everything else (isd, graph, deltas, mask/unresolved, provenance) as the base. The R file passes the export gate
before use: a_cfg3 its export record and the default bit-equality gate; b-e the configuration's pinned manifest.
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
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_pipeline import weight_export as WE  # noqa: E402

CB = WE.CODEBASE
PROJECT = PP.root("project")  # project folder (project_paths.py)
SHARED = PP.root("pipeline_study")
CANON = WE.CANON
OUTW = CB / "edge_pipeline" / "outputs" / "pipeline_study" / "weights"
CFG_DIR = CB / "edge_pipeline" / "configs" / "pipeline_study"
SPLIT = CB / "metrics" / "splits" / "split100.json"
ALPHA = CB / "illumination_edge" / "outputs" / "shadow_isd" / "shadow_isd.json"
SWEEP = CB / "edge_pipeline" / "outputs" / "region_sweep"
LINK = CB / "edge_pipeline" / "outputs" / "region_linking2" / "branchA"
LINK_MANIFEST_SHA = "fb901154f55375de8df1c188207564e84463ab0cf9a32ea22cf97edd9fbb71a8"
ARMS = ("a_cfg3", "b_disc_cand", "c_disc_conf", "d_soft_conf", "e_sobel_cont")
ARM_F = "f_cand_ceiling"          # added after Stage 1's registration (owner; DECISIONS 2026-12-12, arm f)
ALIAS = {(ARM_F, "none", "frozen"): "ceiling_contour_weight"}   # the bundle id the owner named
GEOMS = ("none", "depth", "depthfold", "full")
REGS = ("frozen", "cand", "candlink")
SEED = 20261212
TERCILES = ((None, 4.70, "low"), (4.70, 7.20, "mid"), (7.20, None, "high"))
AC = 4.7                         # the region candidate's alpha rule (combined_region.AC)
GEOM_TOL = 0.001                 # upsampling check: <= 2 float16 ulps near 1


def br():
    spec = importlib.util.spec_from_file_location("bundle_reader", CB / "edge_pipeline" / "edge_pipeline" / "bundle_reader.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


BR = br()
ENV_HASH = WE.sha(CB / "edge_pipeline" / "env.lock")


def split_table():
    d = json.loads(SPLIT.read_text())["images"]
    return {r["stem"]: r for r in d} if isinstance(d, list) else dict(d)


def all80():
    t = split_table()
    return [s for s, r in t.items() if r["split"] in ("train", "val")]


def bundle_id(arm, geom, reg):
    return ALIAS.get((arm, geom, reg), f"{arm}.g_{geom}.r_{reg}")


# ---------------------------------------------------------------- image sets (registered before any optimum result)
def imagesets():
    t, al = split_table(), {s: v["alpha_map"] for s, v in json.loads(ALPHA.read_text()).items()}
    group = lambda s: "the38" if t[s]["set"] == "draw54" else "the42"
    terc = lambda a: next(n for lo, hi, n in TERCILES if (lo is None or a >= lo) and (hi is None or a < hi))
    train = sorted(s for s, r in t.items() if r["split"] == "train")
    rng = np.random.default_rng(SEED)
    screen, cells = [], {}
    for g in ("the42", "the38"):
        for _, _, n in TERCILES:
            cand = sorted(s for s in train if group(s) == g and terc(al[s]) == n)
            pick = sorted(rng.choice(cand, 2, replace=False).tolist())
            cells[f"{g}/{n}"] = dict(candidates=len(cand), picked=pick)
            screen += pick
    rng2 = np.random.default_rng(SEED)
    the38_train = sorted(s for s in train if group(s) == "the38")
    p38 = str(rng2.choice(the38_train, 1)[0])
    panel = ["taiwei_cui_070", "taiwei_cui_075", "taiwei_cui_084", p38]
    info = {s: dict(split=t[s]["split"], group=group(s), alpha_map=al[s], tercile=terc(al[s]), glossy=bool(t[s]["glossy_pool"]))
            for s in sorted(set(screen) | set(panel))}
    out = dict(seed=SEED, rule="numpy default_rng(seed); per group (the42, the38) then tercile (low, mid, high): choice of 2 "
               "without replacement from the sorted train stems of that cell. Panel: 070, 075, 084 (information) and one "
               "draw from the sorted train stems of the 38 with a fresh default_rng(seed).",
               terciles_deg=[4.70, 7.20], alpha="illumination_edge/outputs/shadow_isd/shadow_isd.json alpha_map",
               sets=dict(screen12=sorted(screen), panel4=panel, all80=all80()), cells=cells, images=info)
    for p in (CFG_DIR / "imagesets.json", SHARED / "manifests" / "imagesets.json"):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(dict(screen12=out["sets"]["screen12"], panel4=panel, cells=cells), indent=1))
    return out


STEMS_FILE = None      # --stems-file: a custom image list (whitespace-separated stems) used in place of a named set


def image_set(name):
    if STEMS_FILE:
        return Path(STEMS_FILE).read_text().split()
    return json.loads((CFG_DIR / "imagesets.json").read_text())["sets"][name]


# ---------------------------------------------------------------- inputs
def load_bundle(d, stem):
    meta = json.loads((Path(d) / f"{stem}.json").read_text())
    with np.load(Path(d) / f"{stem}.npz", allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    if BR.content_hash(arrays, meta) != meta["content_hash"]:
        raise SystemExit(f"{d}/{stem}: content hash mismatch")
    return arrays, meta


def geom_file(stem):
    return CANON / stem / "geom" / "stage_b" / "geom_v1_1" / f"{stem}.npz"


def upsample(w_net, shape):
    """The geometry deliverable's upsampling (geometry/dedicated illum_baseline/outputs.upsample_weights): bilinear,
    half-pixel centres (cv2.resize INTER_LINEAR) on float64, clipped to [0.05, 1]; stored as float16 like the deliverable w."""
    H, W = shape
    up = cv2.resize(np.asarray(w_net, np.float64), (W, H), interpolation=cv2.INTER_LINEAR)
    return np.clip(up, WE.W_MIN, 1.0).astype(np.float16)


def geometry(stem, variant, base_meta, shape):
    if variant == "none":
        return None, dict(variant="none")
    f = geom_file(stem)
    h = WE.sha(f)
    if h != base_meta["provenance"]["inputs"]["geom"]:
        raise SystemExit(f"{stem}: geometry file differs from the configuration-3 bundle's input")
    z = np.load(f)
    if variant == "full":
        g, how = z["w"], "stored full-resolution geom_v1_1 w (the deliverable the pipeline's geometry term reads)"
    elif variant == "depth":
        g, how = upsample(z["depth_w_net"], shape), "upsample(depth_w_net)"
    elif variant == "depthfold":
        g, how = upsample(np.minimum(z["depth_w_net"], z["fold_w_net"]), shape), "upsample(min(depth_w_net, fold_w_net))"
    else:
        raise SystemExit(variant)
    if tuple(g.shape) != tuple(shape):
        raise SystemExit(f"{stem}: geometry {g.shape} vs {shape}")
    return g.astype(np.float32), dict(variant=variant, file=str(f.relative_to(PROJECT)), sha256=h, how=how,
                                      upsampling="cv2.resize INTER_LINEAR (half-pixel centres) on float64, clip [0.05, 1], float16")


def region_source(stem, reg):
    if reg == "frozen":
        return None
    if reg == "cand":
        a = json.loads(ALPHA.read_text())[stem]["alpha_map"]
        return SWEEP / ("phi1.5" if a < AC else "phi3.43") / stem / "bundle_depth_default"
    if reg == "candlink":
        return LINK / "winner_bundles"
    raise SystemExit(reg)


_LINKMAN = {}


def link_manifest():
    if not _LINKMAN:
        p = LINK / "manifest_winner.json"
        if WE.sha(p) != LINK_MANIFEST_SHA:
            raise SystemExit("manifest_winner.json differs from the registered fb901154...")
        _LINKMAN.update(json.loads(p.read_text()))
    return _LINKMAN


def weight_R(stem, arm):
    """The arm's R, through the export gate."""
    f = OUTW / arm / f"{stem}.npz"
    R = np.load(f)["R"]
    rec = json.loads((OUTW / arm / f"{stem}.json").read_text())
    if arm == "a_cfg3":
        cfg = WE.load_weight_config()
        if not rec["info"]["gate"]["passed"] or rec["entry"] != WE.entry(R) or rec["weight_config"]["param_hash"] != cfg["param_hash"]:
            raise SystemExit(f"{stem}: a_cfg3 export gate / record mismatch")
    else:
        cfg = WE.load_weight_config(CFG_DIR / "weights" / f"{arm}.json")
        g = WE.registered_gate(cfg, stem, R)
        m = json.loads((CB / cfg["reference"]["manifest"]).read_text())["images"][stem]
        if not g["passed"] or m["file_sha256"] != WE.sha(f):
            raise SystemExit(f"{stem}: {arm} export gate failed {g}")
    return R, cfg, WE.sha(f)


# ---------------------------------------------------------------- one bundle
def build_one(job):
    cv2.setNumThreads(1)
    stem, arm, geom, reg, force = job
    bid = bundle_id(arm, geom, reg)
    dest = SHARED / "bundles" / bid
    if not force and (dest / f"{stem}.json").exists():
        b = BR.read_bundle(dest, stem, expect_env_hash=ENV_HASH)
        return stem, bid, "kept", b["content_hash"]
    arrays, meta = load_bundle(CANON / stem / "bundle", stem)
    base_hash = meta["content_hash"]
    shape = arrays["w"].shape
    R, cfg, rsha = weight_R(stem, arm)
    gw, ginfo = geometry(stem, geom, meta, shape)
    w, t_i, t_g = WE.shape(R, gw)
    arrays["w"], arrays["w_illum_term"], arrays["w_geom_term"] = w, t_i, t_g
    rinfo = dict(variant=reg)
    if reg != "frozen":
        src = region_source(stem, reg)
        ra, rm = load_bundle(src, stem)
        if reg == "candlink":
            man = link_manifest()
            for ext in ("npz", "json"):
                if man[f"winner_bundles/{stem}.{ext}"] != WE.sha(src / f"{stem}.{ext}"):
                    raise SystemExit(f"{stem}: winner bundle differs from manifest fb901154...")
        if ra["group_ids"].shape != shape:
            raise SystemExit(f"{stem}: region shape")
        for k in [k for k in arrays if k.startswith("region/")]:
            del arrays[k]
        arrays.update({k: v for k, v in ra.items() if k.startswith("region/")})
        arrays["group_ids"] = ra["group_ids"]
        meta["region"], meta["groups"] = rm["region"], rm["groups"]
        rinfo.update(source=str((src / f"{stem}.npz").relative_to(PROJECT)), npz_sha256=WE.sha(src / f"{stem}.npz"),
                     content_hash=rm["content_hash"])
    meta["pipeline_study"] = dict(stage=0, bundle_id=bid, arm=arm, geometry=ginfo, regions=rinfo,
                                  smoothness_weight=WE.record(cfg), R_file=str((OUTW / arm / f"{stem}.npz").relative_to(PROJECT)),
                                  R_sha256=rsha, combination="w = clip(min(T_illum(R), T_geom), 0.05, 1); T_geom = 1 for geometry none",
                                  base=dict(bundle=str((CANON / stem / "bundle").relative_to(PROJECT)), content_hash=base_hash),
                                  note="provenance describes the configuration-3 base (graph, isd, inputs); w and the region slot are "
                                       "replaced as recorded here",
                                  builder=WE.sha(Path(__file__)))
    meta["content_hash"] = BR.content_hash(arrays, meta)
    meta["created"] = dt.datetime.now().isoformat(timespec="seconds")
    dest.mkdir(parents=True, exist_ok=True)
    tmp = dest / f".{stem}.tmp.npz"
    np.savez_compressed(tmp, **arrays)
    tmp.replace(dest / f"{stem}.npz")
    (dest / f"{stem}.json").write_text(json.dumps(meta, indent=1))
    b = BR.read_bundle(dest, stem, expect_env_hash=ENV_HASH)
    if not (np.array_equal(b["w"], w) and np.array_equal(b["group_ids"], arrays["group_ids"])):
        raise SystemExit(f"{bid}/{stem}: read-back differs")
    if bid == "a_cfg3.g_none.r_frozen":
        cz = load_bundle(CANON / stem / "bundle", stem)[0]
        if set(cz) != set(arrays) or not all(np.array_equal(cz[k], arrays[k]) for k in cz):
            raise SystemExit(f"{stem}: configuration-3 bundle arrays differ from the canonical bundle")
    return stem, bid, "built", meta["content_hash"]


def jobs_for(stems, arms, geoms, regs, force=False):
    return [(s, a, g, r, force) for a in arms for g in geoms for r in regs for s in stems]


def build(setname, arms, geoms, regs, workers, force=False):
    stems = image_set(setname)
    J = jobs_for(stems, arms, geoms, regs, force)
    t0 = time.time()
    with ProcessPoolExecutor(min(workers, 8), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(build_one, J, chunksize=4))
    n = {k: sum(r[2] == k for r in res) for k in ("built", "kept")}
    print(f"{setname}: {len(J)} bundles ({n}) in {time.time() - t0:.0f} s")
    return res


def ready(setname, arms, geoms, regs, flag_set=None):
    stems = image_set(setname)
    (SHARED / "manifests").mkdir(parents=True, exist_ok=True)
    (SHARED / "ready").mkdir(parents=True, exist_ok=True)
    out = {}
    for a in arms:
        for g in geoms:
            for r in regs:
                bid = bundle_id(a, g, r)
                d = SHARED / "bundles" / bid
                files, ch = {}, {}
                for s in stems:
                    b = BR.read_bundle(d, s, expect_env_hash=ENV_HASH)      # content hash + env hash
                    ps = b["meta"]["pipeline_study"]
                    if (ps["arm"], ps["geometry"]["variant"], ps["regions"]["variant"]) != (a, g, r):
                        raise SystemExit(f"{bid}/{s}: tagged {ps['arm']} {ps['geometry']['variant']} {ps['regions']['variant']}")
                    for ext in ("npz", "json"):
                        files[f"bundles/{bid}/{s}.{ext}"] = WE.sha(d / f"{s}.{ext}")
                    ch[s] = b["content_hash"]
                man = dict(bundle_id=bid, arm=a, geometry=g, regions=r, imageset=setname, stems=stems,
                           bundle_dir=f"bundles/{bid}", reader="edge_pipeline/edge_pipeline/bundle_reader.read_bundle "
                           "(training: common.loss_inputs / matinputs.read; e2e_solve --bundle-dir <abs path>)",
                           env_hash=ENV_HASH, content_hashes=ch, files=files)
                fs = flag_set or setname
                mp = SHARED / "manifests" / f"{bid}__{fs}.json"
                mp.write_text(json.dumps(man, indent=1))
                h = WE.sha(mp)
                (SHARED / "ready" / f"{bid}__{fs}.json").write_text(json.dumps(
                    dict(bundle_id=bid, imageset=setname, n_images=len(stems), manifest=f"manifests/{bid}__{fs}.json",
                         manifest_sha256=h, written=dt.datetime.now().isoformat(timespec="seconds")), indent=1))
                out[bid] = h
                print(f"ready {bid}__{fs}: manifest {h}")
    return out


# ---------------------------------------------------------------- geometry upsampling check (label-free)
def geomcheck_one(stem):
    cv2.setNumThreads(1)
    z = np.load(geom_file(stem))
    meta = json.loads((CANON / stem / "geom" / "stage_b" / "geom_v1_1" / f"{stem}.json").read_text())
    up = upsample(z["w_net"], z["w"].shape)
    d = np.abs(up.astype(np.float64) - z["w"].astype(np.float64))
    comb = np.minimum.reduce([z["depth_w_net"], z["fold_w_net"], z["laplacian_w_net"]])
    return stem, dict(max_abs=float(d.max()), share_differ=float((d > 0).mean()), wnet_is_min_of_channels=bool(np.array_equal(comb, z["w_net"])),
                      channels=meta.get("combined", {}).get("channels"), shape=list(z["w"].shape))


def geomcheck(workers):
    with ProcessPoolExecutor(min(workers, 8), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = dict(ex.map(geomcheck_one, all80()))
    s = dict(n=len(res), max_abs=max(r["max_abs"] for r in res.values()),
             median_share_differ=float(np.median([r["share_differ"] for r in res.values()])),
             all_within_tol=all(r["max_abs"] <= GEOM_TOL for r in res.values()),
             wnet_min_of_channels_all=all(r["wnet_is_min_of_channels"] for r in res.values()),
             channels={str(r["channels"]) for r in res.values()})
    s["channels"] = sorted(s["channels"])
    p = CB / "edge_pipeline" / "outputs" / "pipeline_study" / "geomcheck.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(dict(summary=s, per_image=res), indent=1))
    print(json.dumps(s, indent=1))



# ---------------------------------------------------------------- region variants (B; DECISIONS 33b5d49)
VARMAPS = PP.legacy("codebase-reflection") / "training" / "outputs" / "region_failure" / "group_maps"
VARIANT_PINS = CFG_DIR / "region_variants_pins.json"     # {variant: manifest.json SHA-256}, from the reflection DECISIONS


def variant_manifest(variant):
    pins = json.loads(VARIANT_PINS.read_text())
    mp = VARMAPS / variant / "manifest.json"
    if WE.sha(mp) != pins[variant]:
        raise SystemExit(f"{variant}: manifest.json differs from the SHA-256 pinned in the reflection DECISIONS")
    m = json.loads(mp.read_text())
    return m.get("files", m)


def build_variant(job):
    """d first derivative, geometry none, regions = the variant's group map on its base region slot."""
    cv2.setNumThreads(1)
    stem, variant, force = job
    bid = f"d_soft_conf.g_none.r_{variant}"
    dest = SHARED / "bundles" / bid
    if not force and (dest / f"{stem}.json").exists():
        return stem, bid, "kept", BR.read_bundle(dest, stem, expect_env_hash=ENV_HASH)["content_hash"]
    files = variant_manifest(variant)
    mdir = VARMAPS / variant
    # size-capped variants (<parent>_capN) store only <stem>.npz (group_ids); the base comes from the parent's json
    exts = ("npz", "json") if (mdir / f"{stem}.json").exists() else ("npz",)
    for ext in exts:
        key = next((k for k in files if k.endswith(f"{stem}.{ext}")), None)
        if key is None or files[key] != WE.sha(mdir / f"{stem}.{ext}"):
            raise SystemExit(f"{variant}/{stem}.{ext}: not the file listed in the variant manifest")
    if "json" in exts:
        mj = json.loads((mdir / f"{stem}.json").read_text())
    else:
        parent = variant.rsplit("_cap", 1)[0] if "_cap" in variant else variant.rsplit("_lift", 1)[0]
        pf = variant_manifest(parent)
        pkey = next((k for k in pf if k.endswith(f"{stem}.json")), None)
        if pkey is None or pf[pkey] != WE.sha(VARMAPS / parent / f"{stem}.json"):
            raise SystemExit(f"{variant}/{stem}: the parent {parent}'s json is not the one its pinned manifest lists")
        mj = json.loads((VARMAPS / parent / f"{stem}.json").read_text())
        mj["rule"] = f"{'size cap' if '_cap' in variant else 'lift-only merge guard'} of {parent} (RULE.md of {variant})"
    base = Path(mj["base_bundle"])
    if WE.sha(base) != mj["base_bundle_sha256"]:
        raise SystemExit(f"{variant}/{stem}: the map's base bundle changed since the map was written")
    reg = base.parent.name.split(".r_")[1]
    if reg not in ("cand", "frozen"):
        raise SystemExit(f"{variant}: unexpected base {base.parent.name}")
    src = SHARED / "bundles" / f"d_soft_conf.g_none.r_{reg}"
    arrays, meta = load_bundle(src, stem)
    ba, _ = load_bundle(base.parent, stem)
    for k in [k for k in ba if k.startswith("region/")] + ["group_ids"]:
        if not np.array_equal(ba[k], arrays[k]):
            raise SystemExit(f"{variant}/{stem}: region slot of the map's base differs from arm d's base ({k})")
    z = np.load(mdir / f"{stem}.npz")
    L = arrays["group_ids"].astype(np.int64)
    labels = z["labels"] if "labels" in z.files else np.unique(L)
    if not np.array_equal(labels, np.unique(L)):
        raise SystemExit(f"{variant}/{stem}: map labels differ from the base's region labels")
    if "groups" in z.files:
        groups = z["groups"]
    else:      # maps that store only group_ids (v2b): each base region must carry exactly one group id
        pr = np.unique(np.stack([L.ravel(), z["group_ids"].astype(np.int64).ravel()], 1), axis=0)
        if len(pr) != len(labels) or not np.array_equal(pr[:, 0], labels):
            raise SystemExit(f"{variant}/{stem}: a base region spans more than one group in the map")
        groups = pr[:, 1]
    lut = np.zeros(int(labels.max()) + 1, np.int32)
    lut[labels] = groups
    gm = lut[L].astype(np.int32)
    if not np.array_equal(gm, z["group_ids"]):
        raise SystemExit(f"{variant}/{stem}: the map's group_ids are not its labels -> groups table on the base")
    arrays["group_ids"], arrays["region/groups"] = gm, gm
    arrays["region/link_table"] = np.c_[labels, groups].astype(np.int64)
    meta["groups"] = dict(source=f"{meta['groups']['source']}+region_variant", status="emitted",
                          variant=dict(name=variant, rule=mj.get("rule"), map=str((mdir / f"{stem}.npz").relative_to(PROJECT)),
                                       map_sha256=WE.sha(mdir / f"{stem}.npz"), manifest_sha256=WE.sha(mdir / "manifest.json"),
                                       base_region=reg, base_bundle=str(base.relative_to(PROJECT)), base_bundle_sha256=mj["base_bundle_sha256"]))
    ps = meta["pipeline_study"]
    ps["bundle_id"] = bid
    ps["regions"] = dict(variant=variant, base=reg, group_map=str((mdir / f"{stem}.npz").relative_to(PROJECT)),
                         group_map_sha256=WE.sha(mdir / f"{stem}.npz"), source_bundle=f"bundles/d_soft_conf.g_none.r_{reg}")
    ps["builder"] = WE.sha(Path(__file__))
    meta["content_hash"] = BR.content_hash(arrays, meta)
    meta["created"] = dt.datetime.now().isoformat(timespec="seconds")
    dest.mkdir(parents=True, exist_ok=True)
    tmp = dest / f".{stem}.tmp.npz"
    np.savez_compressed(tmp, **arrays)
    tmp.replace(dest / f"{stem}.npz")
    (dest / f"{stem}.json").write_text(json.dumps(meta, indent=1))
    b = BR.read_bundle(dest, stem, expect_env_hash=ENV_HASH)
    if not np.array_equal(b["group_ids"], gm):
        raise SystemExit(f"{bid}/{stem}: read-back differs")
    return stem, bid, "built", meta["content_hash"]


def build_variants(variants, stems, workers, force=False):
    J = [(s, v, force) for v in variants for s in stems]
    with ProcessPoolExecutor(min(workers, 8), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(build_variant, J, chunksize=4))
    print(f"{len(J)} variant bundles ({ {k: sum(r[2] == k for r in res) for k in ('built', 'kept')} })")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("imagesets", "geomcheck", "build", "ready", "variants"))
    ap.add_argument("--set", default="screen12")
    ap.add_argument("--arms", nargs="*", default=list(ARMS))
    ap.add_argument("--geoms", nargs="*", default=["none"])
    ap.add_argument("--regs", nargs="*", default=["frozen"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--flag-set", help="name of the image set in the manifest / ready file names (default: --set)")
    ap.add_argument("--stems-file", help="custom image list for build / ready (name it with --set and --flag-set)")
    a = ap.parse_args()
    global STEMS_FILE
    STEMS_FILE = a.stems_file
    if a.cmd == "imagesets":
        imagesets()
    elif a.cmd == "geomcheck":
        geomcheck(a.workers)
    elif a.cmd == "variants":
        stems = [x for x in image_set("all80") if split_table()[x]["split"] == "train"]
        build_variants(a.regs, stems, a.workers, a.force)
    elif a.cmd == "build":
        build(a.set, a.arms, a.geoms, a.regs, a.workers, a.force)
    else:
        ready(a.set, a.arms, a.geoms, a.regs, a.flag_set)


if __name__ == "__main__":
    main()
