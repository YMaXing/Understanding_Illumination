#!/usr/bin/env python3
"""Link lists for soft linking (METRICS.md "Solve-based forensics ... and link lists", part 2; TRAIN ONLY). For
v2_frozen_c0.10_a200_g0.7 and v2b_cand_c0.10_a200_g0.7, per train image: the base group map (s2), each base label's
linked group, and every linked pair of base labels once (a < b) with δχ, adjacency and the covered share. Grader env:

    training/grade.sh tools/link_lists.py
"""

import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402
import region_failure as RF  # noqa: E402
import region_failure_modes as RFM  # noqa: E402
import chroma_v2b as V2B  # noqa: E402

OUT = RF.OUT / "link_lists"
RULES = {
    "v2_frozen_c0.10_a200_g0.7": "Base: frozen regions (a_cfg3.g_none.r_frozen s2). Linking: V2 — average linkage on D = dχ / 0.10 over regions with "
                                 "area ≥ 200 and ≥ 20 interior pixels; adjacent regions with covered share ≥ 0.7 get D = ∞; cut at 1. χ: material_linking "
                                 "(per-pixel ISD map), region median over interior valid pixels.",
    "v2b_cand_c0.10_a200_g0.7": "Base: candidate regions (a_cfg3.g_none.r_cand s2). Linking: V2 with one ISD per image — χ = l − (l·n)n with n the image's "
                                "median ISD; otherwise as V2 (δχ 0.10, A_min 200, guard 0.7, average linkage, cut at 1).",
}
FIELDS = ("base_ids: int32 (H, W), the base group map (s2); labels: int64 (R,), base labels ascending; group: int64 (R,), each label's linked group "
          "(numbering as the written group map: 1..G by smallest label); pairs: int64 (P, 2), every pair a < b of base labels in one linked group, "
          "once; dchi: float64 (P,), ‖χ̃_a − χ̃_b‖ in the variant's chromaticity; adjacent: bool (P,), at least one S1 rag row between the two "
          "regions; covered_share: float64 (P,), rag covered / |Γ| over the shared boundary (NaN if not adjacent).")


def one(job):
    import cv2
    cv2.setNumThreads(1)
    s = job
    M_ = RFM.ML()
    out = {}
    # V2 on frozen regions
    fr = RFM.read(RF.SHARED / "bundles" / RF.MAPS["frozen"], s)
    img = M_.load_rgb(RFM.C3 / s / "images" / f"{s}.tif")
    Df = M_.describe(fr["s2"], M_.pixel_fields(img, M_.load_isd(RFM.C3 / s / "isd" / f"{s}_isd.tiff", img.shape)))
    adj_f = RFM.s2_adjacency(fr["s1"], fr["s2"], fr["rag"])
    gf = RFM.link_groups(M_, Df, M_.eligible(Df, 200), 0.10, 0.7, adj_f)
    # V2b on candidate regions
    ca, Dc, G, _ = V2B.groups_for(s)
    adj_c = RFM.s2_adjacency(ca["s1"], ca["s2"], ca["rag"])
    from region_group_maps import renumber  # noqa: E402
    gc = renumber(RFM.link_groups(M_, Dc, M_.eligible(Dc, 200), 0.10, 0.7, adj_c))
    for v, s2, D, g, adj in (("v2_frozen_c0.10_a200_g0.7", fr["s2"], Df, gf, adj_f), ("v2b_cand_c0.10_a200_g0.7", ca["s2"], Dc, gc, adj_c)):
        written = np.load(RF.OUT / "group_maps" / v / f"{s}.npz")["group_ids"]
        ok = bool(np.array_equal(RFM.apply_lut(s2, D.labels, g), written))
        P, dchi, ad, cov = [], [], [], []
        for grp in np.unique(g):
            idx = np.flatnonzero(g == grp)
            for i in range(len(idx)):
                for j in range(i + 1, len(idx)):
                    a, b = int(D.labels[idx[i]]), int(D.labels[idx[j]])
                    P.append((a, b))
                    dchi.append(float(np.linalg.norm(D.chi[idx[i]] - D.chi[idx[j]])))
                    e = adj.get((a, b))
                    ad.append(e is not None)
                    cov.append(e[1] / e[0] if e and e[0] else np.nan)
        d = OUT / v
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / f"{s}.npz", base_ids=s2.astype(np.int32), labels=D.labels.astype(np.int64), group=g.astype(np.int64),
                            pairs=np.array(P, np.int64).reshape(-1, 2), dchi=np.array(dchi), adjacent=np.array(ad, bool), covered_share=np.array(cov))
        out[v] = dict(matches_group_map=ok, n_labels=int(len(D.labels)), n_groups=int(g.max()), n_pairs=len(P),
                      sha256=hashlib.sha256((d / f"{s}.npz").read_bytes()).hexdigest())
    return s, out


def main():
    ims = RF.train_stems()
    with ProcessPoolExecutor(4) as ex:
        res = dict(ex.map(one, ims))
    for v, rule in RULES.items():
        d = OUT / v
        (d / "RULE.md").write_text(f"# Link list: {v}\n\n{rule}\n\nFields of <stem>.npz: {FIELDS}\n\nGroup maps: training/outputs/region_failure/group_maps/{v}/ "
                                   "(lut[s2] equals them on every image). Registered: METRICS.md \"Solve-based forensics of the twelve region variants, and "
                                   "link lists for soft linking\". Train images only.\n")
        man = dict(variant=v, n_images=len(res), files={f"{s}.npz": res[s][v]["sha256"] for s in sorted(res)},
                   rule_md=hashlib.sha256((d / "RULE.md").read_bytes()).hexdigest())
        (d / "manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True))
        print(v, "all match group maps:", all(res[s][v]["matches_group_map"] for s in res),
              "pairs total", sum(res[s][v]["n_pairs"] for s in res), "median per image", int(np.median([res[s][v]["n_pairs"] for s in res])),
              "manifest", hashlib.sha256((d / "manifest.json").read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
