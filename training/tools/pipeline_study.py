#!/usr/bin/env python3
"""Pipeline study, GPU side (METRICS.md "Pipeline study, GPU side"): parity, timing and concurrency, and the arm harness.
Nothing is adopted; train and val only; outputs only under <Project>/pipeline_study/runs/.

    training/run.sh   tools/pipeline_study.py init                                   # writes arms/configuration_3.json
    training/run.sh   tools/pipeline_study.py parity                                 # item 2, solves (torch env, GPU)
    training/grade.sh tools/pipeline_study.py parity-grade                           # item 2, grades (grader env)
    training/run.sh   tools/pipeline_study.py timing                                 # item 3
    training/run.sh   tools/pipeline_study.py run --arm ARM.json --imageset SET [--stems ...] --conc N [--cap C]
    training/run.sh   tools/pipeline_study.py status --arm ARM.json --imageset SET

An arm file (JSON): {"name": str, "smoothness": "frozen" | manifest path, "geometry": null | manifest path,
"regions": "frozen" | manifest path, "variant": "first" | "hessian" | "laplacian" | "mix"}. Relative manifest paths are
read against <Project>/pipeline_study/. Readiness: an arm with any manifest needs ready/<name>__<imageset>.json (its
"stems" / "images" list, if present, is the image list); configuration 3 (all frozen) needs none.
A manifest (JSON): {"images": {stem: entry}} (or a list of entries with "stem"); an entry is
{"bundle": dir} (an edge_pipeline bundle, read by phase7m_L.read: bundle_reader with the env-hash check) or
{"path": file, "sha256": hex, "key": array name} (an .npz / .npy; the SHA-256 must match). A manifest may instead give
"bundle_dir" at its top level for every image. Smoothness takes w; geometry takes w (or "key"); regions take group_ids,
n and the four masks from a bundle, or "regions" and the masks band / sky / saturated / small from an .npz.
"""

import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PJ  # noqa: E402  (data roots: project_paths.py; PP is pd_param here)
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402

PROJECT = PJ.root("project")  # project folder (project_paths.py)
PS = PJ.root("pipeline_study")
RUNS = PS / "runs"
READY = PS / "ready"
ARMS = PS / "arms"
PS_BUNDLES = PS / "bundles"
PS_MANIFESTS = PS / "manifests"
CANON_IMG = CM.OUT / "phase7m" / "M" / "e2e_cfg3"                           # <stem>/images/<stem>.tif (the CPU session's README)
C3B = CM.EDGE / "outputs" / "phase7m" / "bundles" / "illum_only_regions_v3_soft_b4_g0.5"
SNAP = CM.OUT / "phase7m" / "M" / "iters_cfg3" / "cap_20000"
SNAP_ROWS = CM.OUT / "oracle_headroom" / "rows" / "snapshot_60.json"
FROZEN_CAP = 20000
PARITY_STEMS = ("amir_adnan_005", "amir_adnan_080", "taiwei_cui_071")      # phase7m_M.five()[:3]
TOL_LOGR = 1e-3                                                             # Part M's rule
TIMING_SEED = 20261212
TIMING_N = (1, 2, 4, 8)
SAFE_RATIO = 1.20
SAFE_MEM = 0.90
BUDGET_RUNS = 240 + 260
G3 = np.ones(3) / np.sqrt(3)
TAUS = [0.10, 0.30]
# Owner, 2026-12-12: the ceiling_contour region bundles failed their gate and must not be used in any stage.
DENY_BUNDLE_IDS = {"ceiling_contour": "owner 2026-12-12: region bundles failed their gate; not used in any stage"}
DENY_FLAGS = {"ceiling_contour__all80.json"}
# Test solves (owner's go in the GPU session's chat, 2026-12-15): `run --test` only, under the split-guard override of
# codebase-pipeline (edge_pipeline/test_override.py, PIPELINE_TEST_FRONTEND token). Solving only: TO.admits installs an
# audit hook that refuses every annotation read; no grade is computed here. Run folders must carry ".test20".
TEST = False
TO = None
TEST_SET = "test20"
C3_TEST_RUN = "a_cfg3.g_none.r_frozen.test20"          # configuration 3's test 20k solves (the mix's k reads them)
C3_TEST_BUNDLE = "a_cfg3.g_none.r_frozen"


def enable_test():
    """Load the override from codebase-pipeline and require its token; from here on only the 20 test stems are admitted."""
    global TEST, TO
    import importlib.util
    spec = importlib.util.spec_from_file_location("_to", PJ.REPO / "edge_pipeline" / "edge_pipeline" / "test_override.py")
    TO = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(TO)
    if not TO.active():
        raise SystemExit("--test: PIPELINE_TEST_FRONTEND must be the exact-set token")
    TEST = True

    def test_guard(stem):
        """Replaces common.assert_allowed (read_bundle, log_I, phase7m_L ...) in test mode: the override's test stems
        only (train / val refused here), with the annotation refusal installed by TO.admits."""
        if not TO.admits(stem):
            raise CM.SplitRefused(f"{stem}: not admitted by the test override (test mode)")
    CM.assert_allowed = test_guard


def allowed(stem):
    """Train / val as before; in test mode the test stems only, admitted by the override (annotation reads refused)."""
    if TEST:
        if not TO.admits(stem):
            raise SystemExit(f"{stem}: not admitted by the test override")
    else:
        CM.assert_allowed(stem)


def deny_dir(d):
    d = Path(d).resolve()
    for b in DENY_BUNDLE_IDS:
        if d == (PS / "bundles" / b).resolve():
            raise SystemExit(f"{d}: refused ({DENY_BUNDLE_IDS[b]})")


C3_ARM = dict(name="configuration_3", smoothness="frozen", geometry=None, regions="frozen", variant="first")

# Soft linking (soft-link session, registered in DECISIONS.md 2026-12-13 before any real-image run): an arm's optional
# "soft_link" block runs training/pd_link.py on the arm's own bundle (regions = its group_ids = the base s2) with link
# pairs from a link-list manifest whose SHA-256 the arm pins. The eight registered settings: link set × form × λ.
SOFTLINK_SETS = {   # tag: (link set = group-map variant, base bundle id, hard-merge bundle id, lift-target run)
    "v2f": ("v2_frozen_c0.10_a200_g0.7", "d_soft_conf.g_none.r_frozen", "d_soft_conf.g_none.r_v2_frozen_c0.10_a200_g0.7",
            "d_soft_conf.g_none.r_frozen"),
    "v2b": ("v2b_cand_c0.10_a200_g0.7", "d_soft_conf.g_none.r_cand", "d_soft_conf.g_none.r_v2b_cand_c0.10_a200_g0.7",
            "d_soft_conf.g_none.r_cand"),
}
# (name label, pd_link form, λ_link). Lift-only is "liftfc": the floor c_g ≥ ĉ_g and the ceiling c_g ≤ max(ĉ_g, max over
# kept partners ĉ_h), no pin (amendment after softlit12, 9bef755: the pin + floor lift arms did not converge). The six
# "lift" (pin + floor) settings of 14781eb are retired; their 72 solves stay in their folders, flagged unconverged.
SOFTLINK_FORMS = (("liftfc", "lift", 3e-4), ("liftfc", "lift", 1e-3), ("liftfc", "lift", 1e-2), ("sym", "sym", 1e-3))
SOFTLINK_RETIRED = {f"sl_{t}_lift_l{l}" for t in ("v2f", "v2b") for l in ("3e-4", "1e-3", "1e-2")}
SOFTLINK_MARGIN = 0.1
CAP40K = ".cap40k"                                                  # the continuation rule: a cold re-run to cap 40,000


def softlink_name(tag, label, lam):
    return f"sl_{tag}_{label}_l{lam:.0e}".replace("e-0", "e-")


def softlink_settings():
    return {softlink_name(t, lb, l): dict(tag=t, form=f, lam_link=l) for t in SOFTLINK_SETS for lb, f, l in SOFTLINK_FORMS}


def sha_file(p):
    return CM.sha256(p)


def sha_arr(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def git_info():
    g = lambda *a: subprocess.run(["git", "-C", str(CM.CODEBASE), *a], capture_output=True, text=True).stdout.strip()
    dirty = g("status", "--porcelain", "--", "training/training", "training/tools/pipeline_study.py")
    return dict(commit=g("rev-parse", "HEAD"), dirty=bool(dirty), dirty_files=dirty.splitlines())


# ---------------------------------------------------------------- arms and manifests
def load_arm(path):
    path = Path(path)
    a = json.loads(path.read_text())
    if a.get("bundle_id") in DENY_BUNDLE_IDS:
        raise SystemExit(f"{a['bundle_id']}: refused ({DENY_BUNDLE_IDS[a['bundle_id']]})")
    if "bundle_id" in a:                      # the CPU session's contract (amendment 2): one bundle id carries w, regions, masks, n
        a.setdefault("name", a["bundle_id"])
        a.setdefault("smoothness", "bundle")
        a.setdefault("regions", "bundle")
    for k in ("name", "smoothness", "regions", "variant"):
        if k not in a:
            raise SystemExit(f"{path}: arm field {k!r} missing")
    a.setdefault("geometry", None)
    from training import pd_terms as PT
    if a["variant"] not in PT.VARIANTS:
        raise SystemExit(f"{path}: unknown variant {a['variant']!r}")
    if a.get("soft_link") is not None:
        check_softlink_arm(a, path)
    if a.get("lit") is not None:
        check_lit_arm(a, path)
    a["_path"], a["_sha256"] = str(path.resolve()), sha_file(path)
    return a


def check_softlink_arm(a, path):
    """A soft-link arm must be one of the registered settings, exactly: first derivative, geometry none, no smoothness /
    region manifests, the setting's base bundle, λ, form and margin, and a pinned link-list manifest SHA-256."""
    sl = a["soft_link"]
    reg = softlink_settings().get(sl.get("setting"))
    if reg is None:
        raise SystemExit(f"{path}: soft_link.setting {sl.get('setting')!r} is not a registered setting")
    lset, base, hard, targets = SOFTLINK_SETS[reg["tag"]]
    want = dict(form=reg["form"], lam_link=reg["lam_link"], margin=SOFTLINK_MARGIN, degree_scale=True, link_set=lset,
                hard_merge_bundle_id=hard, targets_run=targets, floor=reg["form"] == "lift", ceiling=reg["form"] == "lift")
    bad = {k: (sl.get(k), v) for k, v in want.items() if sl.get(k, False if k == "ceiling" else None) != v}
    if bad:
        raise SystemExit(f"{path}: soft_link differs from the registered setting: {bad}")
    if a.get("bundle_id") != base or a["variant"] != "first" or a.get("geometry") is not None or a.get("solver"):
        raise SystemExit(f"{path}: a soft-link arm is {base}, variant first, geometry none, the Stage 1 solver")
    want_sfx = "." + sl["setting"]
    if a.get("lit") is not None:
        raise SystemExit(f"{path}: soft link and the lit penalty together are a later batch (owner), not registered")
    if a.get("out_suffix") == want_sfx + CAP40K:                     # the continuation: snap_at [20000], run with --cap 40000
        if a.get("snap_at") != [20000]:
            raise SystemExit(f"{path}: a {CAP40K} arm keeps its 20k iterate: snap_at [20000]")
    elif a.get("out_suffix") != want_sfx or a.get("snap_at"):
        raise SystemExit(f"{path}: out_suffix must be {want_sfx!r} (no snap_at), or {want_sfx + CAP40K!r} with snap_at [20000]")
    if not sl.get("links_manifest") or not sl.get("links_manifest_sha256"):
        raise SystemExit(f"{path}: the link-list manifest and its SHA-256 must be pinned")
    if not Path(sl["links_manifest"]).is_absolute():
        raise SystemExit(f"{path}: links_manifest must be an absolute path")


# The "never brighter than lit" penalty (owner, 2026-12-13; registered in DECISIONS.md): arm d, frozen regions;
# ℓ_lit = the per-image, per-channel 95th percentile of first-pass log L (runs/d_soft_conf.g_none.r_frozen); six settings.
LIT_PERCENTILE = 95
LIT_MARGINS = (0.1, 0.2)
LIT_LAMBDAS = (0.3, 1.0, 3.0)
LIT_BASE = "d_soft_conf.g_none.r_frozen"


def lit_name(m, lam):
    return f"lit_p{LIT_PERCENTILE}_m{m:g}_l{lam:g}"


def lit_settings():
    return {lit_name(m, l): dict(margin=m, lam_lit=l) for m in LIT_MARGINS for l in LIT_LAMBDAS}


def check_lit_arm(a, path):
    """A lit arm must be one of the six registered settings exactly: arm d's frozen bundle, first derivative, geometry
    none, the Stage 1 solver, a levels file at the registered percentile pinned by SHA-256."""
    lc = a["lit"]
    reg = lit_settings().get(lc.get("setting"))
    if reg is None:
        raise SystemExit(f"{path}: lit.setting {lc.get('setting')!r} is not a registered setting")
    if lc.get("margin") != reg["margin"] or lc.get("lam_lit") != reg["lam_lit"] or lc.get("percentile") != LIT_PERCENTILE:
        raise SystemExit(f"{path}: lit differs from the registered setting {reg} (percentile {LIT_PERCENTILE})")
    if not lc.get("levels") or not lc.get("levels_sha256") or not Path(lc["levels"]).is_absolute():
        raise SystemExit(f"{path}: lit.levels (absolute) and levels_sha256 must be pinned")
    if a.get("bundle_id") != LIT_BASE or a["variant"] != "first" or a.get("geometry") is not None or a.get("solver") \
            or a.get("snap_at") or a.get("out_suffix") != "." + lc["setting"]:
        raise SystemExit(f"{path}: a lit arm is {LIT_BASE}, first derivative, geometry none, Stage 1, out_suffix '.<setting>'")


def lit_inputs(a, stem, content_hash):
    """u = the image's per-channel level + the margin, and the x pin (the first pass's means of a and b), from the pinned
    levels file (training/tools/lit_levels.py)."""
    lc = a["lit"]
    got = sha_file(lc["levels"])
    if got != lc["levels_sha256"]:
        raise SystemExit(f"{lc['levels']}: SHA-256 {got[:12]} != the arm's {lc['levels_sha256'][:12]}")
    lv = json.loads(Path(lc["levels"]).read_text())
    if lv.get("percentile") != LIT_PERCENTILE or lv.get("run") != LIT_BASE:
        raise SystemExit(f"{lc['levels']}: not the registered percentile / first-pass run")
    e = lv["stems"].get(stem)
    if e is None or e["content_hash"] != content_hash:
        raise SystemExit(f"{lc['levels']}: no level for {stem}, or its first pass is of another bundle")
    level = np.asarray(e["lit_level"], np.float64)
    return level + lc["margin"], np.asarray(e["pin_x"], np.float64), dict(levels=lc["levels"], levels_sha256=got,
                                                                         lit_level=level.tolist(), margin=lc["margin"],
                                                                         lam_lit=lc["lam_lit"], pin_x=e["pin_x"])


def softlink_inputs(a, stem, regions, content_hash):
    """Link pairs (region labels) and, for lift-only, the targets' run. Checks: the link-list manifest's SHA-256 (pinned
    in the arm), the per-image file's SHA-256 (in that manifest), the hard-merge bundle's file SHA-256 (in its screen12
    manifest), its s2 equal to the solve's region map, and the pairs equal to every pair inside one of its groups."""
    from training.pd_link import clique_pairs
    sl = a["soft_link"]
    mf = Path(sl["links_manifest"])
    got = sha_file(mf)
    if got != sl["links_manifest_sha256"]:
        raise SystemExit(f"{mf}: SHA-256 {got[:12]} != the arm's {sl['links_manifest_sha256'][:12]}")
    man = json.loads(mf.read_text())
    files = man.get("files", man)
    lf = mf.parent / f"{stem}.npz"
    want = files.get(f"{stem}.npz") if isinstance(files, dict) else None
    want = want.get("sha256") if isinstance(want, dict) else want
    if not want or sha_file(lf) != want:
        raise SystemExit(f"{lf}: missing from the link-list manifest or SHA-256 mismatch")
    z = np.load(lf)
    key = sl.get("pairs_key", "pairs")
    if key not in z.files:
        raise SystemExit(f"{lf}: no array {key!r} (arrays: {z.files}); set soft_link.pairs_key")
    pairs = np.asarray(z[key])[:, :2].astype(np.int64)
    hb = PS_BUNDLES / sl["hard_merge_bundle_id"] / f"{stem}.npz"
    rel, hsha = str(hb.relative_to(PS)), sha_file(hb)
    listed = [json.loads(p.read_text())["files"].get(rel) for p in sorted(PS_MANIFESTS.glob(f"{sl['hard_merge_bundle_id']}__*.json"))]
    if hsha not in listed:
        raise SystemExit(f"{hb}: SHA-256 not listed in any of its manifests")
    zh = np.load(hb)
    if not np.array_equal(zh["region/s2"].astype(np.int64), regions):
        raise SystemExit(f"{stem}: the hard-merge bundle's s2 differs from the solve's region map")
    lt = zh["region/link_table"]
    ref = clique_pairs(lt[:, 0], lt[:, 1])
    norm = lambda p: {tuple(r) for r in np.sort(p, 1).tolist() if r[0] != r[1]}
    if norm(pairs) != norm(ref):
        raise SystemExit(f"{lf}: pairs differ from the hard-merge bundle's groups ({len(norm(pairs))} vs {len(norm(ref))})")
    prov = dict(links_manifest=str(mf), links_manifest_sha256=got, links_file=str(lf), links_file_sha256=want, pairs_key=key,
                n_pairs_file=int(len(pairs)), hard_merge_bundle=str(hb), hard_merge_bundle_sha256=hsha)
    c_hat = pin_x = None
    if sl["form"] == "lift":                                       # targets and floor (and ceiling); the pin only without a ceiling
        d = RUNS / sl["targets_run"] / stem
        rec = json.loads((d / f"{stem}_optimum.json").read_text())
        if rec.get("status") != "completed" or rec.get("variant") != "first" or rec.get("content_hash") != content_hash:
            raise SystemExit(f"{d}: not a completed first-derivative solve of this bundle")
        zt = np.load(d / f"{stem}_optimum.npz")
        c_hat = zt["c"].astype(np.float64)
        pin_x = None if sl.get("ceiling") else zt["x"].astype(np.float64).mean((1, 2))   # the pin (retired lift arms only)
        prov |= dict(pin_x=None if pin_x is None else pin_x.tolist(), targets=str(d / f"{stem}_optimum.npz"), targets_sha256=sha_file(d / f"{stem}_optimum.npz"),
                     targets_it=rec["it"], targets_gap_rel=rec["gap_rel"])
    return pairs, c_hat, pin_x, prov


def frozen(a):
    return a["smoothness"] == "frozen" and a["regions"] == "frozen" and a["geometry"] is None and "bundle_id" not in a


def out_name(a):
    """runs/<name>/: the bundle id for the first variant with no GPU-side geometry (the CPU session's layout), else
    <bundle id>.l_<variant>[.gx_<geometry manifest stem>]."""
    if "bundle_id" not in a:
        return a["name"]
    n = a["bundle_id"]
    if a["variant"] != "first":
        n += f".l_{a['variant']}"
    if a["geometry"] is not None:
        n += f".gx_{Path(a['geometry']).stem}"
    return n + a.get("out_suffix", "")


def bundle_ready(a, imageset, manifest_imageset=None):
    """ready/<bundle id>__<set>.json must exist and hold the SHA-256 of manifests/<bundle id>__<set>.json."""
    fl = READY / f"{a['bundle_id']}__{imageset}.json"
    if fl.name in DENY_FLAGS or a["bundle_id"] in DENY_BUNDLE_IDS:
        raise SystemExit(f"{fl.name}: refused (owner 2026-12-12: failed gate)")
    if not fl.exists():
        raise SystemExit(f"waiting for bundles: {fl} does not exist")
    fj = json.loads(fl.read_text())
    mf = PS / fj.get("manifest", f"manifests/{a['bundle_id']}__{imageset}.json")
    got = sha_file(mf)
    if got != fj["manifest_sha256"]:
        raise SystemExit(f"{mf}: SHA-256 {got[:12]} != the flag's {fj['manifest_sha256'][:12]}")
    m = json.loads(mf.read_text())
    if m["bundle_id"] != a["bundle_id"] or m.get("imageset") != (manifest_imageset or imageset):
        raise SystemExit(f"{mf}: bundle id / image set mismatch")
    deny_dir(PS / m["bundle_dir"])
    if m.get("env_hash") and m["env_hash"] != CM.sha256(CM.EDGE_ENV_LOCK):
        raise SystemExit(f"{mf}: env_hash differs from edge_pipeline/env.lock")
    return list(m["stems"]), dict(path=str(fl), sha256=sha_file(fl)), dict(path=str(mf), sha256=got, content_hashes=m["content_hashes"],
                                                                           bundle_dir=str((PS / m["bundle_dir"]).resolve()))


def flag_path(a, imageset):
    return READY / f"{a['name']}__{imageset}.json"


def manifest_path(p):
    p = Path(p)
    return p if p.is_absolute() else PS / p


def load_manifest(p):
    p = manifest_path(p)
    m = json.loads(p.read_text())
    ims = m.get("images", m.get("entries", m.get("stems")))
    if isinstance(ims, list):
        ims = {e["stem"]: e for e in ims} if ims and isinstance(ims[0], dict) else {s: {} for s in ims}
    if ims is None:
        raise SystemExit(f"{p}: no images / entries / stems")
    return dict(path=p, sha256=sha_file(p), top=m, images=ims)


def entry_of(man, stem):
    if stem not in man["images"]:
        raise SystemExit(f"{man['path']}: no entry for {stem}")
    e = dict(man["images"][stem])
    if not ({"bundle", "path", "npz"} & set(e)) and "bundle_dir" in man["top"]:
        e["bundle"] = man["top"]["bundle_dir"]
    return e


def resolve(base, p):
    p = Path(p)
    return p if p.is_absolute() else base / p


def read_entry(man, stem, want):
    """want: 'w' (smoothness), 'geom' (geometry weight) or 'regions'. Returns (dict of arrays, provenance)."""
    import phase7m_L as ML
    e = entry_of(man, stem)
    base = man["path"].parent
    if "bundle" in e:
        d = resolve(base, e["bundle"])
        deny_dir(d)
        b = ML.read(d, stem)
        prov = dict(kind="bundle", bundle=str(d), content_hash=b["content_hash"], config_hash=b["config_hash"])
        if want in ("w", "geom"):
            return dict(w=b["w"]), prov
        return dict(regions=b["regions"], n=b["n"], masks=b["masks"]), prov
    f = resolve(base, e.get("path", e.get("npz")))
    if "sha256" not in e:
        raise SystemExit(f"{man['path']}: {stem} entry has no sha256")
    got = sha_file(f)
    if got != e["sha256"]:
        raise SystemExit(f"{man['path']}: {stem} file {f} SHA-256 {got[:12]} != recorded {e['sha256'][:12]}")
    z = np.load(f)
    prov = dict(kind="file", path=str(f), sha256=got)
    if want in ("w", "geom"):
        if isinstance(z, np.ndarray):
            return dict(w=z), prov
        key = e.get("key") or ("w" if "w" in z.files else "w_geom")
        return dict(w=z[key]), prov | dict(key=key)
    key = e.get("key", "regions")
    masks = {k: z[k].astype(bool) for k in ("band", "sky", "saturated", "small")}
    return dict(regions=z[key].astype(np.int64), masks=masks, n=z["n"] if "n" in z.files else None), prov | dict(key=key)


def geometry_min(w_smooth, w_geom):
    """The geometry switch: final weight = min(smoothness weight, geometry weight) per pixel."""
    if w_geom.shape != w_smooth.shape:
        raise ValueError(f"geometry weight {w_geom.shape} != smoothness weight {w_smooth.shape}")
    return np.minimum(w_smooth, w_geom.astype(w_smooth.dtype))


def arm_inputs(a, stem):
    """Loss inputs for one image of an arm, and their provenance. Configuration 3 = common.loss_inputs on its bundle,
    exactly as e2e_solve.py and phase7m_M.solve_one read it."""
    import phase7m_L as ML
    allowed(stem)
    if "bundle_id" in a:
        man = a["_manifest"]
        li = CM.loss_inputs(man["bundle_dir"], stem)                    # bundle_reader: content hash and env hash checked
        if li["content_hash"] != man["content_hashes"][stem]:
            raise SystemExit(f"{stem}: bundle content hash {li['content_hash'][:12]} != manifest {man['content_hashes'][stem][:12]}")
        prov = dict(bundle_id=a["bundle_id"], bundle_dir=man["bundle_dir"], content_hash=li["content_hash"], config_hash=li["config_hash"],
                    manifest=dict(path=man["path"], sha256=man["sha256"]), manifests={})
    else:
        li = CM.loss_inputs(str(C3B), stem)
        prov = dict(c3_bundle=str(C3B), c3_content_hash=li["content_hash"], c3_config_hash=li["config_hash"], manifests={})
    prov["content_hash"], prov["config_hash"] = li["content_hash"], li["config_hash"]
    out = dict(w=li["w"], n=li["n"], regions=li["regions"], eligible=li["eligible"])
    if a.get("lam_map"):                     # per-pixel material weight (owner's decision 3: c_fuse_q02_step_objmask)
        if a["lam_map"] == "bundle":
            man = a["_manifest"]
            bd = Path(man["bundle_dir"])
            bd = bd if bd.is_absolute() else PS / bd
            with np.load(bd / f"{stem}.npz", allow_pickle=False) as z:
                arrays = {k: z[k] for k in z.files}
            bmeta = json.loads((bd / f"{stem}.json").read_text())
            if CM.bundle_reader().content_hash(arrays, bmeta) != man["content_hashes"][stem] or "lam" not in arrays:
                raise SystemExit(f"{stem}: bundle lam missing or the bundle's content hash differs from the manifest")
            lamv = arrays["lam"]
        elif a["lam_map"] == "ones":         # the registered parity check only: lambda = 1 everywhere
            lamv = np.ones(li["w"].shape, np.float32)
        else:
            raise SystemExit(f"lam_map {a['lam_map']!r}: 'bundle' or 'ones'")
        if lamv.shape != li["w"].shape or not np.all(np.isfinite(lamv)) or lamv.min() <= 0:
            raise SystemExit(f"{stem}: lam map shape / values invalid")
        out["lam"] = lamv.astype(np.float64)
        prov["lam"] = dict(source=a["lam_map"], sha256=sha_arr(lamv), values=sorted(set(np.unique(lamv).round(4).tolist()))[:8])
    if a["regions"] not in ("frozen", "bundle"):
        man = load_manifest(a["regions"])
        r, p = read_entry(man, stem, "regions")
        out["regions"] = r["regions"]
        out["eligible"] = ML.eligible(r["masks"])
        if r.get("n") is not None:
            out["n"] = r["n"]
        prov["manifests"]["regions"] = dict(path=str(man["path"]), sha256=man["sha256"], entry=p)
    if a["smoothness"] not in ("frozen", "bundle"):
        man = load_manifest(a["smoothness"])
        r, p = read_entry(man, stem, "w")
        if r["w"].shape != out["w"].shape:
            raise SystemExit(f"{stem}: smoothness w {r['w'].shape} != {out['w'].shape}")
        out["w"] = r["w"]
        prov["manifests"]["smoothness"] = dict(path=str(man["path"]), sha256=man["sha256"], entry=p)
    if a["geometry"] is not None:
        man = load_manifest(a["geometry"])
        r, p = read_entry(man, stem, "geom")
        out["w"] = geometry_min(out["w"], r["w"])
        prov["manifests"]["geometry"] = dict(path=str(man["path"]), sha256=man["sha256"], entry=p)
    prov["arrays_sha256"] = {k: sha_arr(out[k]) for k in ("w", "n", "regions", "eligible") + (("lam",) if "lam" in out else ())}
    return out, prov


# ---------------------------------------------------------------- one image
def solve_image(a, stem, out_dir, cap=FROZEN_CAP, run_meta=None):
    import torch
    from training import pd_fast as PF
    from training import pd_param as PP
    from training import pd_solver as PD
    from training import pd_terms as PT
    from phase7l_runs import DELTA, ETA, Q, S
    LAM = 1.0
    t_claim = time.time()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(0)
    li, prov = arm_inputs(a, stem)
    img = CANON_IMG / stem / "images" / f"{stem}.tif"
    if img.exists():                                       # e2e_solve's loader call on the canonical image
        K, IO, cfg = CM.grader_modules()
        lI = IO.load_image(cfg, stem, path=img)["lI"]
        prov["image"] = str(img)
    else:
        lI = CM.log_I(stem)
        prov["image"] = "grader default path"
    args = (lI.transpose(2, 0, 1), li["n"].transpose(2, 0, 1), li["w"], li["regions"], li["eligible"], Q, LAM, DELTA, ETA)
    t_read = time.time() - t_claim
    var = a["variant"]
    scale = None
    snaps_saved = None
    link_rec = None
    if a.get("soft_link") is not None or a.get("lit") is not None:       # pd_link.solve (soft link or the lit penalty)
        from training import pd_link as PL
        want = set(a.get("snap_at") or ())   # the continuation rule's 20k iterate (soft-link .cap40k arms only)
        if want and (a.get("soft_link") is None or want != {20000}):
            raise SystemExit("snap_at: only [20000], on a soft-link .cap40k arm")
        snap_x = {}

        def cb(it, x64, c64):
            if it in want:
                snap_x[it] = (x64.float().cpu().numpy(), c64.float().cpu().numpy())
        sl = a.get("soft_link")
        if sl is not None:
            pairs, c_hat, pin_x, lprov = softlink_inputs(a, stem, li["regions"], prov["content_hash"])
            kw = dict(form=sl["form"], c_hat=c_hat, pin_x=pin_x, margin=sl["margin"], degree_scale=sl["degree_scale"], floor=sl["floor"],
                      ceiling=sl.get("ceiling", False))
            lam_link = sl["lam_link"]
        else:
            pairs, lprov, kw, lam_link = np.zeros((0, 2), np.int64), None, {}, 0.0
        cprov = None
        if a.get("lit") is not None:
            lit_u, pin_lit, cprov = lit_inputs(a, stem, prov["content_hash"])
            kw |= dict(lit_u=lit_u, lam_lit=a["lit"]["lam_lit"], pin_x=pin_lit)
        kw |= dict(kind="an_bg", device="cuda")
        Pf = PL.LinkProblem(*args, pairs, lam_link, dtype=torch.float32, **kw)
        Pg = PL.LinkProblem(*args, pairs, lam_link, **kw)
        r = PL.solve(Pf, Pg, s=S, tol=PD.TOL, cap=cap, snap=cb if want else None)
        if want:
            dsn = Path(out_dir) / stem
            dsn.mkdir(parents=True, exist_ok=True)
            snaps_saved = {}
            for it_s, (xs_, cs_) in snap_x.items():
                fs = dsn / f"{stem}_it{it_s}.npz"
                np.savez_compressed(fs, x=xs_, c=cs_)
                snaps_saved[str(it_s)] = dict(path=str(fs), x_sha256=sha_arr(xs_))
        link_rec = dict(setting=sl["setting"] if sl else None, inputs=lprov, n_pairs_in=Pg.n_pairs_in, **r["link"])
        if cprov is not None:
            link_rec["lit"] = cprov | (r["lit"] or {})
    elif var == "first":                     # configuration 3's path: pd_fast.solve with e2e_solve.py's arguments
        Pf = PP.ParamProblem(*args, kind="an_bg", device="cuda", dtype=torch.float32)
        Pg = Pp = PP.ParamProblem(*args, kind="an_bg", device="cuda")
        want = set(a.get("snap_at") or ())   # amendment 8: iterates kept at these iterations (pd_fast.SNAPS), e.g. 20,000
        if want - set(PF.SNAPS):
            raise SystemExit(f"snap_at {sorted(want)} not all in pd_fast.SNAPS {PF.SNAPS}")
        snap_x = {}

        def cb(it, x64, c64):
            if it in want:
                snap_x[it] = (x64.float().cpu().numpy(), c64.float().cpu().numpy())
        if "lam" in li:
            r = solve_lam(Pf, Pg, li["lam"], s=S, tol=PD.TOL, cap=cap, snap=cb if want else None)
        else:
            r = PF.solve("an_bg", Pf, Pg, Pp, li["regions"], s=S, tol=PD.TOL, cap=cap, alt_every=None, snap=cb if want else None)
        if want:
            dsn = Path(out_dir) / stem
            dsn.mkdir(parents=True, exist_ok=True)
            snaps_saved = {}
            for it_s, (xs_, cs_) in snap_x.items():
                fs = dsn / f"{stem}_it{it_s}.npz"
                np.savez_compressed(fs, x=xs_, c=cs_)
                snaps_saved[str(it_s)] = dict(path=str(fs), x_sha256=sha_arr(xs_))
    elif a.get("solver"):                    # Stage 2: the chosen convergence fix (DECISIONS amendment 4)
        import pipeline_conv as PC
        sv = a["solver"]
        scale = variant_scale(stem, PT.VARIANTS[var][2])
        warm = None
        if "c" in sv["combo"]:
            wsrc = RUNS / a["bundle_id"] / stem / f"{stem}_optimum.npz"          # Stage 1 first-derivative solution, same weight
            wrec = json.loads((RUNS / a["bundle_id"] / stem / f"{stem}_optimum.json").read_text())
            if wrec.get("variant") != "first" or wrec.get("status") != "completed":
                raise SystemExit(f"{wsrc}: not a completed first-derivative run")
            warm = PC.stored_warm(wsrc)
            prov["warm_start"] = dict(path=str(wsrc), sha256=sha_file(wsrc))
        inp = dict(lI=lI, n=li["n"], w=li["w"], regions=li["regions"], eligible=li["eligible"])
        cf = sv.get("cont_factor")                # amendment 6: stop at G, continue the same run to cf · it_G
        rr = PC.solve_inputs(inp, var, scale["k"], set(sv["combo"]), sv.get("s", 0.25), stop=not cf, cap=sv["cap"], warm=warm,
                             keep_x=True, tol=sv.get("tol", PD.TOL), cont_factor=cf)
        Pg = rr.pop("_Pg")
        stop_sol = (rr.pop("_x_tol", None), rr.pop("_ct_tol", None))
        r = dict(x=rr.pop("_x"), ct=rr.pop("_ct"), it=rr["it"], converged=rr["converged"], gap=dict(rel=rr["gap_final"]),
                 seconds=rr["seconds"], compile_seconds=rr["compile_seconds"], conv=rr)
        cap = sv["cap"]
        Pf = None
    else:
        scale = variant_scale(stem, PT.VARIANTS[var][2])
        Pf = PT.TermProblem(*args, variant=var, k=scale["k"], device="cuda", dtype=torch.float32)
        Pg = PT.TermProblem(*args, variant=var, k=scale["k"], device="cuda")
        r = PT.solve_fast(Pf, Pg, s=S, tol=PD.TOL, cap=cap)
    stop_rec = None
    if a.get("solver") and a["solver"].get("cont_factor"):
        stop_rec = dict(reached_G=stop_sol[0] is not None, it_G=r["conv"]["it_tol"])
        if stop_sol[0] is not None:                     # the stop solution, written before the 2x record (resume-safe)
            xs, cts = stop_sol
            obs = Pg.objective(xs, cts)
            xs32 = xs.float().cpu().numpy()
            cs32 = (cts * Pg.isq[:, None]).float().cpu().numpy()
            xs64 = xs.double().cpu().numpy()
            lLs = xs64[0][..., None] * li["n"].astype(np.float64) + xs64[1][..., None] * G3
            lRs = lI - lLs
            ds = Path(out_dir).parent / (Path(out_dir).name + ".stopG") / stem
            ds.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(ds / f"{stem}_optimum.npz", x=xs32, c=cs32, log_R=lRs.astype(np.float32), log_L=lLs.astype(np.float32))
            import cv2
            for nm, v in (("R", lRs), ("L", lLs)):
                cv2.imwrite(str(ds / f"{stem}_{nm}.tiff"), np.ascontiguousarray(np.exp(v).astype(np.float32)[..., ::-1]))
            g_at = {h["it"]: h["rel"] for h in r["conv"]["hist"]}
            srec = dict(stem=stem, status="completed", arm=a["name"] + ".stopG", variant=var, scale=scale, model="an_bg", solver=a["solver"],
                        it=r["conv"]["it_tol"], gap_rel=g_at.get(r["conv"]["it_tol"]), converged=True, P_over_N=obs["total"], S=obs["S"],
                        M=obs["M"], config_hash=prov["config_hash"], content_hash=prov["content_hash"], inputs=prov, x_sha256=sha_arr(xs32),
                        continued_to=r["it"], **(run_meta or {}), env=CM.env_record("torch"))
            (ds / f"{stem}_optimum.json").write_text(json.dumps(srec, indent=1, default=float))
            stop_rec["dir"] = str(ds)
    ob = Pg.objective(r["x"], r["ct"])
    x = r["x"].float().cpu().numpy()
    c = (r["ct"] * Pg.isq[:, None]).float().cpu().numpy()
    x64 = r["x"].double().cpu().numpy()
    logL = x64[0][..., None] * li["n"].astype(np.float64) + x64[1][..., None] * G3
    logR = lI - logL
    d = Path(out_dir) / stem
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{stem}_optimum.npz", x=x, c=c, log_R=logR.astype(np.float32), log_L=logL.astype(np.float32))
    import cv2
    for nm, v in (("R", logR), ("L", logL)):
        cv2.imwrite(str(d / f"{stem}_{nm}.tiff"), np.ascontiguousarray(np.exp(v).astype(np.float32)[..., ::-1]))
    rec = dict(stem=stem, status="completed", arm=a["name"], arm_file=a.get("_path"), arm_sha256=a.get("_sha256"),
               variant=var, scale=scale, model="an_bg", lam=LAM, q=Q, s=S, delta=DELTA, eta=ETA, cap=cap, tol=PD.TOL,
               it=r["it"], converged=r["converged"], gap_rel=r["gap"]["rel"], P_over_N=ob["total"], S=ob["S"], M=ob["M"], Q=ob["Q"], E=ob["E"],
               seconds=r["seconds"], config_hash=prov["config_hash"], content_hash=prov["content_hash"],
               solve_seconds=r["seconds"], compile_seconds=r["compile_seconds"], read_seconds=t_read,
               gpu_max_reserved_mib=torch.cuda.max_memory_reserved() / 2 ** 20, inputs=prov,
               x_sha256=sha_arr(x), snapshots=snaps_saved, solver=a.get("solver"), counts=bool(r["converged"]) if a.get("solver") else None, stopG=stop_rec,
               conv={k: v for k, v in r.get("conv", {}).items() if k != "hist"} or None, gap_hist=r.get("conv", {}).get("hist"),
               soft_link=link_rec, Lk=ob.get("Lk"), **(run_meta or {}), env=CM.env_record("torch"))
    del Pf, Pg
    torch.cuda.empty_cache()
    rec["wall_seconds"] = time.time() - t_claim
    tmp = d / f"{stem}_optimum.json.tmp"
    tmp.write_text(json.dumps(rec, indent=1, default=float))
    os.replace(tmp, d / f"{stem}_optimum.json")
    rec["wall_seconds_written"] = time.time() - t_claim
    return rec


_STEP_LAM = None


def _step_bg_lam(x, ct, yx, yy, y2, n, g3, ne, ge, idx, lab, isq, b, ax, ay, wx, wy, sc, labk, lo_t, hi_t):
    """pd_fast._step_bg with the material dual box as per-pixel tensors (lo_t, hi_t) instead of the scalars sc[4], sc[5];
    every other operation as _step_bg (codebase-report objmask_qmap_solve.step_q, 2b49f74)."""
    import torch
    from training import pd_solver as PD
    kq, ke, tau, sigma = sc[0], sc[1], sc[2], sc[3]
    _, H, W = x.shape

    def Lmap(z):
        return z[0][None] * n + z[1][None] * g3

    def LT(u):
        return torch.stack([(u * n).sum(0), (u * g3).sum(0)])

    def D(l):
        return l[:, :, 1:] - l[:, :, :-1], l[:, 1:, :] - l[:, :-1, :]

    def DT(zx, zy):
        g = torch.zeros_like(n)
        g[:, :, 1:] += zx
        g[:, :, :-1] -= zx
        g[:, 1:, :] += zy
        g[:, :-1, :] -= zy
        return g

    ga = torch.stack([torch.zeros(H * W + 1, dtype=x.dtype, device=x.device).index_copy_(0, idx, (y2 * ne).sum(1))[:H * W].reshape(H, W),
                      torch.zeros(H * W + 1, dtype=x.dtype, device=x.device).index_copy_(0, idx, (y2 * ge).sum(1))[:H * W].reshape(H, W)])
    R_, C_ = ct.shape
    gc = torch.zeros((R_ * PD.REP, C_), dtype=ct.dtype, device=ct.device).index_add_(0, labk, y2).view(R_, PD.REP, C_).sum(1) * isq[:, None]
    zx, zy = D(Lmap(x))
    fg = kq * LT(DT(wx * zx, wy * zy)) + ke * x
    x_new = x - tau * (fg + LT(DT(yx, yy)) + ga)
    ct_new = ct - tau * gc
    xb, cb = 2 * x_new - x, 2 * ct_new - ct
    zx, zy = D(Lmap(xb))
    yx = PD._prox_charb_conj(yx + sigma * zx, ax, sigma)
    yy = PD._prox_charb_conj(yy + sigma * zy, ay, sigma)
    Lb = Lmap(xb).reshape(3, -1)
    v = torch.cat([Lb, Lb.new_zeros(3, 1)], 1)[:, idx].T + (cb * isq[:, None])[lab]
    y2 = torch.minimum(torch.maximum(y2 + sigma * v - sigma * b, lo_t), hi_t)
    return x_new, ct_new, yx, yy, y2


def solve_lam(Pf, Pg, lam_map, s, tol, cap, snap=None, check_every=1000):
    """pd_fast.solve (kind an_bg, no alternation) with a per-pixel material weight lambda_p (owner's decision 3): the dual box
    of eligible pixel p is [-lam lambda_p q, lam lambda_p (1 - q)]; in the float64 problem the pinball sum is weighted by
    lam lambda_p (the problem's own lam set to 1) and the dual repair uses the same per-pixel box (objmask_qmap_solve.py
    lines ~101-148, 2b49f74). Warm start, step sizes, gap cadence and snapshots as pd_fast.solve. N = the eligible count."""
    import math
    import torch
    from training import loss as LS
    from training import pd_fast as PF
    global _STEP_LAM
    if _STEP_LAM is None:
        _STEP_LAM = torch.compile(_step_bg_lam, fullgraph=True, dynamic=False)
    f = _STEP_LAM
    sigma = s / math.sqrt(Pf.normK2)
    tau = 0.99 / (Pf.L_f / 2 + Pf.normK2 * sigma)
    lo, hi = -Pf.lam * Pf.q, Pf.lam * (1 - Pf.q)
    dev = Pf.n.device
    x = torch.zeros((2, Pf.H, Pf.W), dtype=Pf.dt, device=dev)
    ct = Pg.warm_c().to(Pf.dt)
    yx = torch.zeros((3, Pf.H, Pf.W - 1), dtype=Pf.dt, device=dev)
    yy = torch.zeros((3, Pf.H - 1, Pf.W), dtype=Pf.dt, device=dev)
    y2 = torch.zeros((Pf.N, 3), dtype=Pf.dt, device=dev)
    data, pad, crop = PF.padded_bg(Pf, tau, sigma, lo, hi)
    le = (Pg.lam * torch.as_tensor(np.asarray(lam_map, np.float64).reshape(-1), device=dev)[Pg.idx])[:, None]   # (N, 1) float64
    q = Pg.q
    Pg.lam = 1.0                                         # the weight lives in le

    def pinball_sum(v, Pg=Pg, le=le):
        return (le * LS.pinball(Pg.b - v, Pg.q)).sum()

    def repair_y2(y2, Pg=Pg, le=le):
        lo_, hi_ = -le * Pg.q, le * (1 - Pg.q)
        s_ = torch.zeros((Pg.R, Pg.C), dtype=y2.dtype, device=y2.device).index_add_(0, Pg.lab, y2)
        sp = s_[Pg.lab]
        slack = torch.where(sp > 0, y2 - lo_, hi_ - y2)
        tot = torch.zeros_like(s_).index_add_(0, Pg.lab, slack)
        frac = torch.clamp(s_.abs() / tot.clamp_min(1e-30), max=1.0)
        return y2 - torch.sign(sp) * slack * frac[Pg.lab]
    Pg.pinball_sum = pinball_sum
    Pg.repair_y2 = repair_y2
    st = pad(x, ct, yx, yy, y2)
    Np = st[4].shape[0]
    lo_t = torch.full((Np, 1), lo, dtype=Pf.dt, device=dev)
    hi_t = torch.full((Np, 1), hi, dtype=Pf.dt, device=dev)
    lo_t[:Pf.N, 0] = (-le[:, 0] * q).to(Pf.dt)
    hi_t[:Pf.N, 0] = (le[:, 0] * (1 - q)).to(Pf.dt)
    step = lambda st: f(*st, *data, lo_t, hi_t)  # noqa: E731
    tc = time.time()
    step(tuple(t.clone() for t in st))
    torch.cuda.synchronize()
    compile_s = time.time() - tc
    d64 = lambda t: t.to(torch.float64)  # noqa: E731

    def gap_of(st):
        xc, ctc, yxc, yyc, y2c = crop(*st)
        y3 = torch.zeros((3, Pg.H, Pg.W), dtype=torch.float64, device=dev)
        return Pg.gap_tight(d64(xc), d64(ctc), d64(yxc), d64(yyc), d64(y2c), y3)

    t0 = time.time()
    it, G, hist = 0, None, []
    while it < cap:
        st = step(st)
        it += 1
        if snap is not None and it in PF.SNAPS:
            xc, ctc, *_ = crop(*st)
            snap(it, d64(xc), d64(ctc) * Pg.isq[:, None])
        if it % check_every == 0 or it == cap:
            G = gap_of(st)
            G.update(it=it, seconds=time.time() - t0)
            hist.append(dict(it=it, rel=G["rel"], NP=G["NP"]))
            if G["rel"] <= tol:
                break
    torch.cuda.synchronize()
    xc, ctc, *_ = crop(*st)
    return dict(x=d64(xc), ct=d64(ctc), it=it, seconds=time.time() - t0, compile_seconds=compile_s, gap=G, hist=hist,
                converged=bool(G is not None and G["rel"] <= tol), offsets=[], tau=tau, sigma=sigma)


def variant_scale(stem, op):
    """k on configuration 3's bundle w at its stored 20k optimum (METRICS item 5), computed once per image and kept."""
    import torch
    from training import pd_terms as PT
    f = RUNS / ("_scale_test20" if TEST else "_scale") / op / f"{stem}.json"
    if f.exists():
        return json.loads(f.read_text())
    if TEST:
        li, ref = c3_test_inputs(stem)
    else:
        li, ref = CM.loss_inputs(str(C3B), stem), SNAP / f"{stem}.npz"
    rec = scale_record(li, ref, op) | dict(stem=stem)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(rec, indent=1))
    return rec


def c3_test_inputs(stem):
    """Test: configuration 3's test bundle (manifest-checked) and its test 20k first-derivative optimum."""
    a = dict(bundle_id=C3_TEST_BUNDLE)
    _, _, man = bundle_ready(a, TEST_SET)
    li = CM.loss_inputs(man["bundle_dir"], stem)
    if li["content_hash"] != man["content_hashes"][stem]:
        raise SystemExit(f"{stem}: configuration 3 test bundle content hash differs from its manifest")
    d = RUNS / C3_TEST_RUN / stem
    rec = json.loads((d / f"{stem}_optimum.json").read_text())
    if rec.get("status") != "completed" or rec.get("variant") != "first" or int(rec.get("cap", 0)) != FROZEN_CAP:
        raise SystemExit(f"{d}: not configuration 3's completed 20k first-derivative test solve")
    return li, d / f"{stem}_optimum.npz"


def scale_record(li, ref, op):
    """k on configuration 3's bundle w at the optimum stored in ref (its x), METRICS item 5."""
    import torch
    from training import pd_terms as PT
    xs = np.load(ref)["x"].astype(np.float64)
    n = torch.as_tensor(li["n"].transpose(2, 0, 1).astype(np.float64), device="cuda")
    g = torch.as_tensor(G3, device="cuda")[:, None, None]
    X = torch.as_tensor(xs, device="cuda")
    L = X[0][None] * n + X[1][None] * g
    rec = PT.scale_k(L, torch.as_tensor(li["w"].astype(np.float64), device="cuda"), op)
    return rec | dict(reference=str(ref), reference_sha256=sha_file(ref), c3_content_hash=li["content_hash"])


def run_json(out_dir, stem):
    """<stem>_optimum.json (e2e_solve's name; amendment 2), or <stem>_run.json in the parity / timing runs made before it."""
    for nm in ("optimum", "run"):
        f = Path(out_dir) / stem / f"{stem}_{nm}.json"
        if f.exists():
            return f
    return Path(out_dir) / stem / f"{stem}_optimum.json"


def completed(out_dir, stem):
    f = run_json(out_dir, stem)
    return f.exists() and json.loads(f.read_text()).get("status") == "completed"


# ---------------------------------------------------------------- workers and the driver
def cmd_worker(a):
    if a.test:
        enable_test()
    arm = load_arm(a.arm)
    if "bundle_id" in arm:
        _, _, arm["_manifest"] = bundle_ready(arm, a.imageset, a.manifest_imageset or None)
    out = Path(a.out)
    locks = out / ".locks"
    locks.mkdir(parents=True, exist_ok=True)
    meta = json.loads(a.meta) if a.meta else {}
    meta |= dict(worker=a.wid, pid=os.getpid())
    for stem in a.stems:
        if completed(out, stem):
            continue
        lk = locks / f"{stem}.lock"
        try:
            fd = os.open(lk, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        try:
            rec = solve_image(arm, stem, out, cap=a.cap, run_meta=meta)
            print(f"w{a.wid} {stem} it {rec['it']} gap {rec['gap_rel']:.2e} wall {rec['wall_seconds']:.1f}s", flush=True)
        except Exception:
            d = out / stem
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{stem}_optimum.json").write_text(json.dumps(dict(stem=stem, status="failed", arm=arm["name"], error=traceback.format_exc(), **meta), indent=1))
            print(f"w{a.wid} {stem} FAILED", flush=True)
        finally:
            lk.unlink(missing_ok=True)


def spawn(arm_file, stems, out, n, cap, meta, log, imageset="", manifest_imageset="", test=False):
    out = Path(out)
    locks = out / ".locks"
    if locks.exists():
        for lk in locks.glob("*.lock"):
            if not completed(out, lk.stem):
                lk.unlink()
    out.mkdir(parents=True, exist_ok=True)
    procs = []
    t0 = time.time()
    with open(log, "a") as lf:
        for i in range(n):
            cmd = [sys.executable, str(Path(__file__).resolve()), "worker", "--arm", str(arm_file), "--out", str(out),
                   "--cap", str(cap), "--wid", str(i), "--meta", json.dumps(meta), "--imageset", imageset,
                   "--manifest-imageset", manifest_imageset, *(["--test"] if test else []), "--stems", *stems]
            procs.append(subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(CM.ROOT)))
        codes = [p.wait() for p in procs]
    return dict(makespan=time.time() - t0, exit_codes=codes)


def imageset_stems(arm, imageset, stems):
    fl = flag_path(arm, imageset)
    flag = None
    if not frozen(arm):
        if not fl.exists():
            raise SystemExit(f"waiting for bundles: {fl} does not exist")
        flag = dict(path=str(fl), sha256=sha_file(fl))
        fj = json.loads(fl.read_text())
        listed = fj.get("stems", fj.get("images")) if isinstance(fj, dict) else None
        if isinstance(listed, dict):
            listed = list(listed)
        if stems and listed and set(stems) != set(listed):
            raise SystemExit(f"--stems differ from the flag's image list ({fl})")
        stems = stems or listed
    if not stems:
        raise SystemExit("no image list: give --stems or a flag that lists them")
    for s in stems:
        allowed(s)
    return list(stems), flag


def status_of(out, stems):
    rows = {}
    for s in stems:
        f = run_json(out, s)
        if not f.exists():
            rows[s] = dict(status="missing")
            continue
        r = json.loads(f.read_text())
        rows[s] = {k: r.get(k) for k in ("status", "it", "converged", "gap_rel", "wall_seconds", "solve_seconds", "gpu_max_reserved_mib")}
    st = [r["status"] for r in rows.values()]
    walls = [r["wall_seconds"] for r in rows.values() if r["status"] == "completed"]
    return dict(n=len(stems), completed=st.count("completed"), failed=st.count("failed"), missing=st.count("missing"),
                wall_seconds_sum=float(sum(walls)), wall_seconds_median=float(np.median(walls)) if walls else None, per_image=rows)


def cmd_run(a):
    if a.test:
        enable_test()
    arm = load_arm(a.arm)
    if "bundle_id" in arm:
        stems, flag, man = bundle_ready(arm, a.imageset, a.manifest_imageset)
        if a.subset:                                   # owner's Stage 1 expansion: a subset of the manifest's images
            if not a.stems or not set(a.stems) <= set(stems):
                raise SystemExit("--subset needs --stems, all in the manifest")
            stems = [s for s in stems if s in set(a.stems)]
        elif a.stems and set(a.stems) != set(stems):
            raise SystemExit("--stems differ from the manifest's")
        if a.train_only:
            bad = [s for s in stems if CM.split_table()[s]["split"] != "train"]
            if bad:
                raise SystemExit(f"--train-only: not train images: {bad}")
        if a.same_stems_as:
            ref = json.loads((PS_MANIFESTS / a.same_stems_as).read_text())["stems"]
            if sorted(ref) != sorted(stems):
                raise SystemExit(f"the manifest's images differ from {a.same_stems_as}'s")
        mtop = json.loads(Path(man["path"]).read_text())
        for kv in a.expect or []:
            k, v = kv.split("=", 1)
            if k in mtop and str(mtop[k]) != v:
                raise SystemExit(f"manifest {k} = {mtop[k]!r}, expected {v!r}")
        for s in stems:
            allowed(s)
        out = RUNS / out_name(arm)
        if TEST and (a.imageset != TEST_SET or not out.name.endswith((".test20", ".test20.cap40k"))):
            raise SystemExit(f"--test: imageset must be {TEST_SET} and the run folder must end in .test20 (got {out.name})")
        if not TEST and ".test20" in out.name:
            raise SystemExit(f"{out.name}: a test run folder needs --test")
        flag = dict(flag, manifest=dict(path=man["path"], sha256=man["sha256"]))
    else:
        stems, flag = imageset_stems(arm, a.imageset, a.stems)
        out = RUNS / arm["name"] / a.imageset
    meta = dict(imageset=a.imageset, flag=flag, code=git_info())
    if meta["code"]["dirty"] and not a.allow_dirty:
        raise SystemExit(f"code is dirty ({meta['code']['dirty_files']}): commit first, or --allow-dirty")
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    sp = spawn(arm["_path"], stems, out, a.conc, a.cap, meta, out / f"_workers__{a.imageset}{a.label}.log", a.imageset, a.manifest_imageset or "",
               test=TEST)
    res = dict(arm=arm["name"], arm_file=arm["_path"], arm_sha256=arm["_sha256"], imageset=a.imageset, flag=flag, conc=a.conc,
               cap=a.cap, code=meta["code"], driver_seconds=time.time() - t0, **sp, **status_of(out, stems))
    (out / f"_status__{a.imageset}{a.label}.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != "per_image"}, indent=1, default=float))


def cmd_softlink_arms(a):
    """Write the eight registered soft-link arm files. --links TAG=MANIFEST:SHA256 per link set (both required). With
    --flag (the pipeline study's hand-off, e.g. ready/softlink12.json), every setting it lists must be registered and its
    form, λ and link-manifest SHA-256 must equal these; settings the flag does not list are not written."""
    links = {}
    for kv in a.links:
        tag, rest = kv.split("=", 1)
        p, sh = rest.rsplit(":", 1)
        if tag not in SOFTLINK_SETS:
            raise SystemExit(f"unknown link set tag {tag!r} (registered: {sorted(SOFTLINK_SETS)})")
        if sha_file(p) != sh:
            raise SystemExit(f"{p}: SHA-256 {sha_file(p)[:12]} != {sh[:12]}")
        links[tag] = (str(Path(p).resolve()), sh)
    if set(links) != set(SOFTLINK_SETS):
        raise SystemExit(f"--links needs every link set: {sorted(SOFTLINK_SETS)}")
    settings = softlink_settings()
    if a.flag:
        fj = json.loads(Path(a.flag).read_text())
        listed = fj["settings"]
        listed = {s["name"]: s for s in listed} if isinstance(listed, list) else listed
        for nm, s in listed.items():
            if nm not in settings:
                raise SystemExit(f"{a.flag}: {nm} is not a registered setting")
            r = settings[nm]
            if (s.get("form"), float(s.get("lam_link"))) != (r["form"], r["lam_link"]) or s.get("links_manifest_sha256") != links[r["tag"]][1]:
                raise SystemExit(f"{a.flag}: {nm} differs from the registration or from --links")
        settings = {k: v for k, v in settings.items() if k in listed}
    if a.settings:
        bad = set(a.settings) - set(settings)
        if bad:
            raise SystemExit(f"not registered: {sorted(bad)}")
        settings = {k: v for k, v in settings.items() if k in a.settings}
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for nm, r in settings.items():
        lset, base, hard, targets = SOFTLINK_SETS[r["tag"]]
        arm = dict(bundle_id=base, variant="first", geometry=None, out_suffix="." + nm + (CAP40K if a.cap40k else ""),
                   soft_link=dict(setting=nm, form=r["form"], lam_link=r["lam_link"], margin=SOFTLINK_MARGIN, degree_scale=True,
                                  link_set=lset, links_manifest=links[r["tag"]][0], links_manifest_sha256=links[r["tag"]][1],
                                  pairs_key=a.pairs_key, hard_merge_bundle_id=hard, targets_run=targets, floor=r["form"] == "lift",
                                  ceiling=r["form"] == "lift"))
        if a.cap40k:
            arm["snap_at"] = [20000]
        f = out / f"{base}{arm['out_suffix']}.json"
        txt = json.dumps(arm, indent=1) + "\n"
        if f.exists() and f.read_text() != txt:
            raise SystemExit(f"{f} exists with other content; not overwritten")
        f.write_text(txt)
        load_arm(f)
        written.append(dict(arm=str(f), sha256=sha_file(f), run=out_name(load_arm(f))))
    print(json.dumps(written, indent=1))


def cmd_lit_arms(a):
    """Write the six registered lit-penalty arms (arm d, frozen regions). --lit-levels LEVELS.json:SHA256."""
    p, sh = a.lit_levels.rsplit(":", 1)
    if sha_file(p) != sh:
        raise SystemExit(f"{p}: SHA-256 {sha_file(p)[:12]} != {sh[:12]}")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for nm, r in lit_settings().items():
        arm = dict(bundle_id=LIT_BASE, variant="first", geometry=None, out_suffix="." + nm,
                   lit=dict(setting=nm, lam_lit=r["lam_lit"], margin=r["margin"], percentile=LIT_PERCENTILE,
                            levels=str(Path(p).resolve()), levels_sha256=sh))
        f = out / f"{LIT_BASE}.{nm}.json"
        txt = json.dumps(arm, indent=1) + "\n"
        if f.exists() and f.read_text() != txt:
            raise SystemExit(f"{f} exists with other content; not overwritten")
        f.write_text(txt)
        written.append(dict(arm=str(f), sha256=sha_file(f), run=out_name(load_arm(f))))
    print(json.dumps(written, indent=1))


def cmd_softlink_parity(a):
    """GPU preflight: one image of a soft-link arm's base bundle solved through pd_link's compiled step at λ_link = 0 (the
    arm's link list loaded and kept, form and pin as the arm, every α 0), against the stored Stage 1 solve of the base
    bundle (runs/<base bundle id>): max |Δ log R| ≤ 1e-3 (Part M's rule); iterations and gap reported. Writes
    runs/_softlink_parity/<setting>__<stem>.json only."""
    import torch
    from training import pd_link as PL
    from training import pd_solver as PD
    from phase7l_runs import DELTA, ETA, Q, S
    arm = load_arm(a.arm)
    if arm.get("soft_link") is None:
        raise SystemExit("not a soft-link arm")
    _, _, arm["_manifest"] = bundle_ready(arm, a.imageset)
    li, prov = arm_inputs(arm, a.stem)
    pairs, c_hat, pin_x, lprov = softlink_inputs(arm, a.stem, li["regions"], prov["content_hash"])
    K, IO, cfg = CM.grader_modules()
    lI = IO.load_image(cfg, a.stem, path=CANON_IMG / a.stem / "images" / f"{a.stem}.tif")["lI"]
    args = (lI.transpose(2, 0, 1), li["n"].transpose(2, 0, 1), li["w"], li["regions"], li["eligible"], Q, 1.0, DELTA, ETA, pairs, 0.0)
    kw = dict(form=arm["soft_link"]["form"], c_hat=c_hat, floor=arm["soft_link"]["floor"], ceiling=arm["soft_link"].get("ceiling", False),
              kind="an_bg", device="cuda")                       # λ 0: no pin, no bounds
    Pf = PL.LinkProblem(*args, dtype=torch.float32, **kw)
    Pg = PL.LinkProblem(*args, **kw)
    r = PL.solve(Pf, Pg, s=S, tol=PD.TOL, cap=FROZEN_CAP)
    x = r["x"].cpu().numpy()
    lR = lI - (x[0][..., None] * li["n"] + x[1][..., None] * G3)
    d = RUNS / arm["bundle_id"] / a.stem
    ref = json.loads((d / f"{a.stem}_optimum.json").read_text())
    lRr = np.load(d / f"{a.stem}_optimum.npz")["log_R"].astype(np.float64)
    res = dict(setting=arm["soft_link"]["setting"], stem=a.stem, max_abs_dlogR=float(np.abs(lR - lRr).max()), tol=TOL_LOGR,
               passes=bool(np.abs(lR - lRr).max() <= TOL_LOGR), it=r["it"], ref_it=ref["it"], gap_rel=r["gap"]["rel"],
               ref_gap_rel=ref["gap_rel"], n_terms=Pg.T, compile_seconds=r["compile_seconds"], seconds=r["seconds"],
               reference=str(d / f"{a.stem}_optimum.npz"), code=git_info())
    out = RUNS / "_softlink_parity"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{res['setting']}__{a.stem}.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


def cmd_status(a):
    arm = load_arm(a.arm)
    out = RUNS / out_name(arm) if "bundle_id" in arm else RUNS / arm["name"] / a.imageset
    stems = a.stems or sorted(p.name for p in out.iterdir() if p.is_dir() and not p.name.startswith("."))
    print(json.dumps(status_of(out, stems), indent=1, default=float))


def cmd_init(a):
    ARMS.mkdir(parents=True, exist_ok=True)
    f = ARMS / "configuration_3.json"
    if f.exists():
        if json.loads(f.read_text()) != C3_ARM:
            raise SystemExit(f"{f} exists and differs")
    else:
        f.write_text(json.dumps(C3_ARM, indent=1))
    print(f, sha_file(f))


# ---------------------------------------------------------------- parity (item 2)
def log_RL(stem, x, n):
    x = x.astype(np.float64)
    L = x[0][..., None] * n.astype(np.float64) + x[1][..., None] * G3
    return CM.log_I(stem) - L, L


def cmd_parity(a):
    cmd_init(a)
    arm_file = ARMS / "configuration_3.json"
    out = RUNS / "parity"
    meta = dict(imageset="parity", flag=None, code=git_info())
    if meta["code"]["dirty"] and not a.allow_dirty:
        raise SystemExit(f"code is dirty ({meta['code']['dirty_files']}): commit first, or --allow-dirty")
    sp = spawn(arm_file, list(PARITY_STEMS), out, 1, FROZEN_CAP, meta, PS / "runs" / "parity.log")
    res = dict(stems=list(PARITY_STEMS), tolerance_log_R=TOL_LOGR, reference=str(SNAP), spawn=sp, per_image={})
    for s in PARITY_STEMS:
        fr = np.load(out / s / f"{s}_optimum.npz")["x"]
        st = np.load(SNAP / f"{s}.npz")["x"]
        n = CM.loss_inputs(str(C3B), s)["n"]
        R1, L1 = log_RL(s, fr, n)
        R0, L0 = log_RL(s, st, n)
        run = json.loads((out / s / f"{s}_run.json").read_text())
        res["per_image"][s] = dict(x_equal=bool(fr.tobytes() == st.tobytes()), x_max_abs=float(np.abs(fr.astype(np.float64) - st).max()),
                                   log_R_max_abs=float(np.abs(R1 - R0).max()), log_L_max_abs=float(np.abs(L1 - L0).max()),
                                   it=run["it"], converged=run["converged"], wall_seconds=run["wall_seconds"])
    pi = res["per_image"].values()
    res["exact"] = all(v["x_equal"] for v in pi)
    res["pass"] = all(v["x_equal"] or (v["log_R_max_abs"] <= TOL_LOGR and v["log_L_max_abs"] <= TOL_LOGR) for v in pi)
    (out / "parity_solve.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


def grade_rows(xdir_of, stems):
    """Rows exactly as oracle_headroom_solve.py grade builds them (n from configuration 3's bundle)."""
    import phase7l as P7
    import phase7m_L as ML
    g = P7.grader("train", TAUS, images=list(stems))
    P = {}
    for s in g.stems:
        x = np.load(xdir_of(s))["x"].astype(np.float64)
        n = ML.read(C3B, s)["n"].astype(np.float64)
        P[s] = g.log_I[s] - (x[0][..., None] * n + x[1][..., None] * G3)
    res = g.grade(P)
    rows = []
    for p in res["pairs"]:
        r = p["rec"]
        if r["used_in_loss"]:
            continue
        J = {f"{t:.2f}": P7.J(p, t) for t in TAUS}
        rows.append(dict(id=r["id"], image=r["image"], kind=r["kind"], ax=r["ax"], ay=r["ay"], bx=r["bx"], by=r["by"], ar=r["ar"], br=r["br"], nI=r["nI"], nL=r["nL"], nR=r["nR"], alpha=r["alpha"],
                         **{f"elig_{k}": not J[k]["exclusions"] for k in J},
                         **{f"fail_{k}": bool(not J[k]["exclusions"] and not J[k]["pass_wide"]) for k in J},
                         **{f"bin_{k}": J[k].get("bin_wide") for k in J}))
    return g.stems, rows


def cmd_parity_grade(a):
    out = RUNS / "parity"
    stems = list(PARITY_STEMS)
    snap = [r for r in json.loads(SNAP_ROWS.read_text())["rows"] if r["image"] in set(stems)]
    S = {r["id"]: r for r in snap}
    _, ctrl = grade_rows(lambda s: SNAP / f"{s}.npz", stems)
    C = {r["id"]: r for r in ctrl}
    # Amendment 1: snapshot_60.json predates the nI / nL / nR / alpha columns (2e2ff99); compare the fields it holds
    sub = lambda r, ref: {k: r[k] for k in ref}
    control = dict(n_snapshot=len(S), n_regraded=len(C), same_ids=set(S) == set(C), fields=sorted(next(iter(S.values()))),
                   n_field_differences=sum(1 for i in S if i in C and sub(C[i], S[i]) != S[i]))
    control["pass"] = control["same_ids"] and control["n_field_differences"] == 0
    res = dict(stems=stems, snapshot_rows=str(SNAP_ROWS), snapshot_rows_sha256=sha_file(SNAP_ROWS), control=control)
    if control["pass"]:
        _, fresh = grade_rows(lambda s: out / s / f"{s}_optimum.npz", stems)
        F = {r["id"]: r for r in fresh}
        keys = [f"{f}_{t}" for f in ("elig", "fail", "bin") for t in ("0.10", "0.30")]
        diff = {i: [k for k in keys if F[i][k] != S[i][k]] for i in S if i in F}
        res["fresh"] = dict(n=len(F), same_ids=set(F) == set(S), n_pairs_differing=sum(1 for v in diff.values() if v),
                            differing=[dict(id=i, fields=v) for i, v in diff.items() if v],
                            nL_max_abs_vs_control=float(max(abs(F[i]["nL"] - C[i]["nL"]) for i in C)),
                            nR_max_abs_vs_control=float(max(abs(F[i]["nR"] - C[i]["nR"]) for i in C)))
        res["pass"] = res["fresh"]["same_ids"] and res["fresh"]["n_pairs_differing"] == 0
    else:
        res["pass"] = False
    (out / "parity_grade.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


# ---------------------------------------------------------------- timing (item 3)
def timing_stems():
    tr = sorted(CM.stems("train"))
    return [tr[i] for i in sorted(np.random.default_rng(TIMING_SEED).choice(len(tr), 8, replace=False))]


def num_col(f, i):
    out = []
    for r in Path(f).read_text().splitlines():
        try:
            out.append(float(r.split(",")[i]))
        except (ValueError, IndexError):
            pass
    return out


def load1():
    return os.getloadavg()[0]


def cmd_timing(a):
    cmd_init(a)
    arm_file = ARMS / "configuration_3.json"
    T = RUNS / "timing"
    T.mkdir(parents=True, exist_ok=True)
    stems = timing_stems()
    meta = dict(imageset="timing", flag=None, code=git_info())
    if meta["code"]["dirty"] and not a.allow_dirty:
        raise SystemExit(f"code is dirty ({meta['code']['dirty_files']}): commit first, or --allow-dirty")
    total_mib = float(subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True).stdout.split()[0])
    if not (T / "warmup" / "_done").exists():
        print("warm-up (cap 200)", flush=True)
        spawn(arm_file, stems, T / "warmup", 1, 200, meta, T / "warmup.log")
        (T / "warmup" / "_done").write_text("")
    modes = {}
    for N in (a.modes or TIMING_N):
        d = T / f"N{N}"
        summ = d / "_summary.json"
        if summ.exists():
            modes[N] = json.loads(summ.read_text())
            continue
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        smi = subprocess.Popen(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits", "-lms", "500"],
                               stdout=open(d / "_smi.csv", "w"), stderr=subprocess.DEVNULL)
        l0 = load1()
        print(f"N={N}", flush=True)
        sp = spawn(arm_file, stems, d, N, FROZEN_CAP, meta, d / "_workers.log")
        l1 = load1()
        smi.terminate()
        smi.wait()
        mem, util = num_col(d / "_smi.csv", 0), num_col(d / "_smi.csv", 1)     # utilization reads "[Unknown Error]" under WSL
        st = status_of(d, stems)
        rec = dict(N=N, makespan=sp["makespan"], exit_codes=sp["exit_codes"], throughput_per_hour=3600 * st["completed"] / sp["makespan"],
                   peak_gpu_mib=max(mem) if mem else None, gpu_total_mib=total_mib, gpu_util_mean=float(np.mean(util)) if util else None,
                   load1_start=l0, load1_end=l1, completed=st["completed"], failed=st["failed"],
                   per_image={s: dict(wall=v.get("wall_seconds"), solve=v.get("solve_seconds"), it=v.get("it"),
                                      reserved_mib=v.get("gpu_max_reserved_mib")) for s, v in st["per_image"].items()})
        summ.write_text(json.dumps(rec, indent=1, default=float))
        modes[N] = rec
        print(json.dumps({k: v for k, v in rec.items() if k != "per_image"}, default=float), flush=True)
    base = {s: v["wall"] for s, v in modes[1]["per_image"].items()}
    out = dict(stems=stems, rule=dict(ratio_max=SAFE_RATIO, mem_frac_max=SAFE_MEM), modes={})
    safe = None
    for N, m in sorted(modes.items(), key=lambda kv: int(kv[0])):
        ratios = [m["per_image"][s]["wall"] / base[s] for s in stems]
        ok = (m["completed"] == len(stems) and float(np.mean(ratios)) <= SAFE_RATIO and m["peak_gpu_mib"] <= SAFE_MEM * m["gpu_total_mib"])
        out["modes"][N] = dict(mean_per_image_wall=float(np.mean([m["per_image"][s]["wall"] for s in stems])),
                               mean_ratio=float(np.mean(ratios)), max_ratio=float(np.max(ratios)), throughput_per_hour=m["throughput_per_hour"],
                               makespan=m["makespan"], peak_gpu_mib=m["peak_gpu_mib"], gpu_util_mean=m["gpu_util_mean"],
                               load1=[m["load1_start"], m["load1_end"]], safe=ok)
        if ok:
            safe = int(N)
    out["safe_concurrency"] = safe
    if safe:
        ms = out["modes"][safe]
        hours = BUDGET_RUNS * ms["mean_per_image_wall"] / safe / 3600
        hours_tp = BUDGET_RUNS / ms["throughput_per_hour"]
        out["budget"] = dict(runs=BUDGET_RUNS, hours_rule=hours, hours_from_throughput=hours_tp, over_16h=hours > 16)
    (T / "timing.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("init", "parity", "parity-grade", "timing"):
        p = sub.add_parser(nm)
        p.add_argument("--allow-dirty", action="store_true")
        p.add_argument("--modes", type=int, nargs="+")
    p = sub.add_parser("run")
    p.add_argument("--arm", required=True)
    p.add_argument("--imageset", required=True)
    p.add_argument("--stems", nargs="+")
    p.add_argument("--conc", type=int, required=True)
    p.add_argument("--manifest-imageset", help="the image set name the manifest records, when the flag's file name uses another")
    p.add_argument("--subset", action="store_true", help="--stems is a subset of the manifest's images")
    p.add_argument("--train-only", action="store_true", help="refuse any image that is not in the train split")
    p.add_argument("--label", default="", help="suffix of the status / log file names")
    p.add_argument("--same-stems-as", help="a manifest file name whose stems the arm's manifest must equal")
    p.add_argument("--expect", nargs="+", help="k=v: manifest top-level fields that, if present, must equal v")
    p.add_argument("--cap", type=int, default=FROZEN_CAP)
    p.add_argument("--allow-dirty", action="store_true")
    p.add_argument("--test", action="store_true", help="the 20 test images under the split-guard override (solving only)")
    p = sub.add_parser("status")
    p.add_argument("--arm", required=True)
    p.add_argument("--imageset", required=True)
    p.add_argument("--stems", nargs="+")
    p = sub.add_parser("worker")
    p.add_argument("--arm", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cap", type=int, default=FROZEN_CAP)
    p.add_argument("--wid", type=int, default=0)
    p.add_argument("--meta", default="")
    p.add_argument("--imageset", default="")
    p.add_argument("--manifest-imageset", default="")
    p.add_argument("--test", action="store_true")
    p.add_argument("--stems", nargs="+", required=True)
    p = sub.add_parser("scalecheck")
    p.add_argument("--op", required=True)
    p.add_argument("--stems", nargs="+", required=True)
    p = sub.add_parser("softlink-arms")
    p.add_argument("--links", nargs="+", required=True, help="TAG=MANIFEST:SHA256 per link set (v2f, v2b)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--flag", help="the pipeline study's hand-off listing the settings to write")
    p.add_argument("--pairs-key", default="pairs", help="the link-list array holding the label pairs")
    p.add_argument("--settings", nargs="+", help="write only these registered settings")
    p.add_argument("--cap40k", action="store_true", help="the continuation arms (<setting>.cap40k, snap_at [20000]; run --cap 40000)")
    p = sub.add_parser("softlink-parity")
    p.add_argument("--arm", required=True)
    p.add_argument("--imageset", default="screen12")
    p.add_argument("--stem", required=True)
    p = sub.add_parser("lit-arms")
    p.add_argument("--lit-levels", required=True, help="LEVELS.json:SHA256 (training/tools/lit_levels.py)")
    p.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    {"init": cmd_init, "parity": cmd_parity, "parity-grade": cmd_parity_grade, "timing": cmd_timing, "run": cmd_run,
     "status": cmd_status, "worker": cmd_worker, "scalecheck": cmd_scalecheck, "softlink-arms": cmd_softlink_arms,
     "lit-arms": cmd_lit_arms, "softlink-parity": cmd_softlink_parity}[a.cmd](a)


def cmd_scalecheck(a):
    """Train only, writes nothing: k by the test path's formula against the stored _scale k. (1) configuration 3's
    pipeline_study bundle with the stored snapshot x (must equal); (2) the same bundle with configuration 3's Stage 1
    20k solve's x (runs/a_cfg3.g_none.r_frozen), as on test (reported)."""
    man = json.loads((PS_MANIFESTS / f"{C3_TEST_BUNDLE}__all80.json").read_text())
    out = {}
    for s in a.stems:
        if CM.split_table()[s]["split"] != "train":
            raise SystemExit(f"{s}: train only")
        li = CM.loss_inputs(str(PS / man["bundle_dir"]), s)
        stored = json.loads((RUNS / "_scale" / a.op / f"{s}.json").read_text())["k"]
        k1 = scale_record(li, SNAP / f"{s}.npz", a.op)["k"]
        k2 = scale_record(li, RUNS / C3_TEST_BUNDLE / s / f"{s}_optimum.npz", a.op)["k"]
        out[s] = dict(stored=stored, bundle_snapshot=k1, bundle_snapshot_equal=k1 == stored, stage1_solve=k2, rel_diff_stage1=abs(k2 - stored) / stored)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
