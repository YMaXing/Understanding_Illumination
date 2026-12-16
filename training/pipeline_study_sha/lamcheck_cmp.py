import json, sys, numpy as np
R = "/mnt/f/NEU_Seattle/CS_7980 Research Capstone/Project/pipeline_study/runs/"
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
