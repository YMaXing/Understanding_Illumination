import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import json, sys, numpy as np
R = str(PP.root("pipeline_study") / "runs") + "/"
s = "taiwei_cui_070"
a = R + f"c_fuse_q02_step.g_none.r_frozen/{s}/{s}_optimum"
b = R + f"c_fuse_q02_step.g_none.r_frozen.lamcheck/{s}/{s}_optimum"
za, zb = np.load(a + ".npz"), np.load(b + ".npz")
ja, jb = json.load(open(a + ".json")), json.load(open(b + ".json"))
eq = {k: bool(np.array_equal(za[k], zb[k])) for k in za.files}
out = dict(arrays_bit_identical=eq, it=(ja["it"], jb["it"]), gap_rel=(ja["gap_rel"], jb["gap_rel"]), P_over_N=(ja["P_over_N"], jb["P_over_N"]),
           x_sha256=(ja["x_sha256"], jb["x_sha256"]), content_hash_same=ja["content_hash"] == jb["content_hash"],
           lam=jb["inputs"].get("lam"), passed=all(eq.values()) and ja["it"] == jb["it"] and ja["x_sha256"] == jb["x_sha256"])
print(json.dumps(out, indent=1))
sys.exit(0 if out["passed"] else 1)
