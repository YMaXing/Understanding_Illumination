"""Load-only check of linked winner bundles with the material loss reader (training.matinputs.read). Usage:
    training/run_cpu.sh tools/linking_loadcheck.py "$PWD" [A|B]   (from training/)"""
import sys, json
from pathlib import Path
import numpy as np
T = Path(sys.argv[1])
sys.path.insert(0, str(T))
from training import matinputs as MI, common as CM
d = T.parent / "edge_pipeline" / "outputs" / "region_linking2" / f"branch{sys.argv[2] if len(sys.argv) > 2 else 'A'}" / "winner_bundles"
MI.RULES["branchA_winner"] = d          # this process only
s = "taiwei_cui_075"
b = MI.read("branchA_winner", s)
with np.load(d / f"{s}.npz") as z:
    gm = z["group_ids"]; s2 = z["region/s2"]
print(json.dumps(dict(reader="training.matinputs.read -> bundle_reader.read_bundle (env-hash checked)", stem=s,
                      regions_equal_group_map=bool(np.array_equal(b["regions"], gm.astype(np.int64))),
                      n_groups=int(len(np.unique(b["regions"]))), n_regions=int(len(np.unique(s2))),
                      eligible_px=int(b["eligible"].sum()), content_hash=b["content_hash"][:16],
                      linking=json.loads((d / f"{s}.json").read_text())["groups"]["linking"]["setting"]), indent=1))
