import json, numpy as np
R = "/mnt/f/NEU_Seattle/CS_7980 Research Capstone/Project/pipeline_study/runs/"
s = "taiwei_cui_070"
runs = {"stored": "c_fuse_q02_step.g_none.r_frozen", "plain_rerun": "c_fuse_q02_step.g_none.r_frozen.detcheck", "lam_ones": "c_fuse_q02_step.g_none.r_frozen.lamcheck"}
Z = {k: np.load(R + f"{v}/{s}/{s}_optimum.npz") for k, v in runs.items()}
J = {k: json.load(open(R + f"{v}/{s}/{s}_optimum.json")) for k, v in runs.items()}
for k in runs:
    print(k, J[k]["it"], J[k]["gap_rel"], J[k]["P_over_N"], J[k]["x_sha256"][:16], J[k]["code"]["commit"][:7])
for a, b in (("stored", "plain_rerun"), ("stored", "lam_ones"), ("plain_rerun", "lam_ones")):
    xa, xb = Z[a]["x"].astype(np.float64), Z[b]["x"].astype(np.float64)
    la, lb = Z[a]["log_R"].astype(np.float64), Z[b]["log_R"].astype(np.float64)
    print(f"{a} vs {b}: x identical {np.array_equal(Z[a]['x'], Z[b]['x'])}, max|dx| {np.abs(xa - xb).max():.3e}, max|dlogR| {np.abs(la - lb).max():.3e}, rel dP/N {abs(J[a]['P_over_N'] - J[b]['P_over_N']) / J[a]['P_over_N']:.2e}")
