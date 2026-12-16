"""Pre-flight for the single test look: solve files and content hashes only (no annotation, no grading)."""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import json, os, sys
R = PP.root("pipeline_study")
SP = str(PP.root("scratch") / "test_look")
G = 0.03747
stems = [l.strip() for l in open(f"{R}/manifests/test20_stems.txt") if l.strip()]
ARMS = {  # run name -> (folder, continuation folder or None, manifest bundle id or None)
 "a_cfg3.g_none.r_frozen": ("a_cfg3.g_none.r_frozen.test20", None, "a_cfg3.g_none.r_frozen"),
 "c_fuse_q02_step.g_none.r_frozen": ("c_fuse_q02_step.g_none.r_frozen.test20", "c_fuse_q02_step.g_none.r_frozen.test20.cap40k", "c_fuse_q02_step.g_none.r_frozen"),
 "d_soft_conf.g_none.r_frozen": ("d_soft_conf.g_none.r_frozen.test20", "d_soft_conf.g_none.r_frozen.test20.cap40k", "d_soft_conf.g_none.r_frozen"),
 "c_disc_conf.g_none.r_frozen": ("c_disc_conf.g_none.r_frozen.test20", "c_disc_conf.g_none.r_frozen.test20.cap40k", "c_disc_conf.g_none.r_frozen"),
 "d_soft_conf.g_none.r_cand": ("d_soft_conf.g_none.r_cand.test20", "d_soft_conf.g_none.r_cand.test20.cap40k", "d_soft_conf.g_none.r_cand"),
 "d_mix": ("d_soft_conf.g_none.r_frozen.l_mix.test20", None, "d_soft_conf.g_none.r_frozen"),
}
ok, rep = True, {}
for run, (f, c, b) in ARMS.items():
    man = json.load(open(f"{R}/manifests/{b}__test20.json"))["content_hashes"]
    d = f"{SP}/tl_{run}"
    os.makedirs(d, exist_ok=True)
    info = dict(n=0, cont=[], still_above=[], missing=[], hash_bad=[])
    for s in stems:
        src = f"{R}/runs/{f}/{s}"
        j = f"{src}/{s}_optimum.json"
        if not (os.path.exists(j) and os.path.exists(f"{src}/{s}_optimum.npz")):
            info["missing"].append(s); continue
        rec = json.load(open(j))
        if c and rec.get("gap_rel", 0) > G:
            cs = f"{R}/runs/{c}/{s}"
            if not os.path.exists(f"{cs}/{s}_optimum.json"):
                info["missing"].append(s + " (40k)"); continue
            src, rec = cs, json.load(open(f"{cs}/{s}_optimum.json"))
            info["cont"].append(s)
            if rec["gap_rel"] > G: info["still_above"].append(s)
        if rec.get("content_hash") != man.get(s): info["hash_bad"].append(s)
        lk = f"{d}/{s}"
        if os.path.islink(lk): os.unlink(lk)
        os.symlink(src, lk); info["n"] += 1
    rep[run] = info
    ok &= info["n"] == 20 and not info["missing"] and not info["hash_bad"]
print(json.dumps(dict(ok=ok, arms=rep), indent=1))
sys.exit(0 if ok else 1)
