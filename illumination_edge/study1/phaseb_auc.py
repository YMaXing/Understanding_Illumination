#!/usr/bin/env python3
"""Phase B step 11: the Phase 1 lightness-like AUCs (theta, D(0.06), S_A; lightness-like m vs i U b; 46 images) on labels_v2
vs the frozen labels. labels_v2 = direct corrections of the reviewed items only (no extrapolation; outputs/study1/phaseb/
labels_v2/frozen_v2_pairs_labels_v2.csv): indifferent items are excluded, unresolved keep their frozen type; variants
primary, S1, S2a, S2b. Same machinery as dperp/p1.py (|s(4)| weights or unweighted; image bootstrap 2000, seed 0).

    illumination_edge/run.sh study1/phaseb_auc.py   # -> outputs/study1/phaseb/auc_labels_v2.json, markdown on stdout
"""

import csv
import json
import sys

import s1common as S

import numpy as np

sys.path.insert(0, str(S.IE / "dperp"))
import p0  # noqa: E402
import p1  # noqa: E402

STATS = {"theta": "θ", "D06": "D(0.06) (stored fine_D)", "S_A": "S_A"}


def main():
    R = list(p0.read_pairs_csv().values())
    v2 = {r["t"]: r for r in csv.DictReader(open(S.OUT / "phaseb" / "labels_v2" / "frozen_v2_pairs_labels_v2.csv", newline=""))}
    res = {}
    for var in ("frozen", "primary", "S1", "S2a", "S2b"):
        rows = []
        for r in R:
            ty, keep = r["type"], True
            if r["set"] == "dev" and r["t"] in v2 and var != "frozen":
                x = v2[r["t"]]
                st = x["v2_status"] if var == "primary" else x[f"status_{var}"]
                ty = x["type"] if var == "primary" else x[f"type_{var}"]
                keep = st != "indifferent"
            if not keep:
                continue
            a = float(r["angle_folded"]) if r["angle_folded"] not in ("", "nan") else float("nan")
            rows.append(dict(image=r["image"], type=ty, light=a <= 15, w4=float(r["w4"]), **{k: float(r[k]) for k in STATS}))
        out = {}
        for wtd in (True, False):
            keep = [x for x in rows if (x["type"] == "m" and x["light"]) or x["type"] in ("i", "b")]
            imgs = sorted({x["image"] for x in keep})
            ix = {s: i for i, s in enumerate(imgs)}
            w = np.array([x["w4"] if wtd else 1.0 for x in keep])
            Wt = p1.boot_weights(np.array([ix[x["image"]] for x in keep]), len(imgs), w, np.random.default_rng(p1.SEED))
            pos = np.array([x["type"] == "m" for x in keep])
            m = {k: p1.Ranked(np.array([x[k] for x in keep]), pos, ~pos).metrics(Wt) for k in STATS}
            out["w" if wtd else "u"] = dict(n_pos=int(pos.sum()), n_neg=int((~pos).sum()),
                                            auc={k: p1._ci(m[k]["auc"]) for k in STATS}, _raw={k: m[k]["auc"] for k in STATS})
        res[var] = out
    for var in ("primary", "S1", "S2a", "S2b"):
        for f in ("w", "u"):
            res[var][f]["delta_vs_frozen"] = {k: p1._ci(res[var][f]["_raw"][k] - res["frozen"][f]["_raw"][k]) for k in STATS}
    for var in res:
        for f in ("w", "u"):
            res[var][f].pop("_raw")
    (S.OUT / "phaseb" / "auc_labels_v2.json").write_text(json.dumps(res, indent=1))
    c = lambda x: f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]"
    d = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"
    L = ["| labels | form | n m / i∪b | " + " | ".join(STATS.values()) + " | " + " | ".join(f"Δ {v} vs frozen" for v in STATS.values()) + " |",
         "|---|---|---|" + "---|" * 6]
    for var in res:
        for f in ("w", "u"):
            e = res[var][f]
            dl = " | ".join(d(e["delta_vs_frozen"][k]) for k in STATS) if "delta_vs_frozen" in e else " | ".join("—" for _ in STATS)
            L.append(f"| {var} | {'|s(4)|-weighted' if f == 'w' else 'unweighted'} | {e['n_pos']} / {e['n_neg']} | " +
                     " | ".join(c(e["auc"][k]) for k in STATS) + f" | {dl} |")
    print("\n".join(L))


if __name__ == "__main__":
    main()
