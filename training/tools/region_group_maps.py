#!/usr/bin/env python3
"""Group maps for the 60 train images: ten linking variants (METRICS.md addendum "group maps for the 60 train images";
ANALYSIS ONLY; TRAIN ONLY). Writes training/outputs/region_failure/group_maps/<variant>/ only; builds no bundle. Grader env:

    training/grade.sh tools/region_group_maps.py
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
import region_failure_report as RR  # noqa: E402
import region_failure_v4 as V4  # noqa: E402

GM = RF.OUT / "group_maps"
TOOLS = Path(__file__).resolve().parent
COMMON = ("Average linkage (scipy, method 'average', fcluster t = 1, criterion 'distance') on material_linking descriptors "
          "(tier 2: chromaticity only, D in units of δχ). Groups numbered 1..G in the order of each group's smallest region "
          "label; regions with area < A_min or < 20 interior pixels stay singletons. covered share = rag covered / |Γ| summed "
          "over the S1 rows mapped to the s2 pair; adjacent = at least one rag row between the regions. Region masks and s2 "
          "are the base bundle's.")
RULES = {
    "v1_cand_c0.10_a200": dict(base="cand", rule="V1: δχ 0.10, A_min 200, no guard."),
    "v1_cand_c0.08_a50": dict(base="cand", rule="V1: δχ 0.08, A_min 50, no guard."),
    "v2_cand_c0.10_a200_g0.7": dict(base="cand", rule="V2: δχ 0.10, A_min 200; adjacent regions with covered share ≥ 0.7 get D = ∞."),
    "v2_frozen_c0.10_a200_g0.7": dict(base="frozen", rule="V2: δχ 0.10, A_min 200; adjacent regions with covered share ≥ 0.7 get D = ∞."),
    "v3_frozen_tier2_c0.06_a200": dict(base="frozen", rule="V3: the tier-2 winner setting c0.06_bnone_tnone_ave_a200 (δχ 0.06, A_min 200, no guard)."),
    "split_cand_far0.15": dict(base="cand", rule="Split rule: A_min 200; adjacent: D = dχ/0.10 if covered share < 0.7 else ∞; non-adjacent: D = dχ/0.15."),
    "split_cand_far0.20": dict(base="cand", rule="Split rule: A_min 200; adjacent: D = dχ/0.10 if covered share < 0.7 else ∞; non-adjacent: D = dχ/0.20."),
    "split_frozen_far0.15": dict(base="frozen", rule="Split rule: A_min 200; adjacent: D = dχ/0.10 if covered share < 0.7 else ∞; non-adjacent: D = dχ/0.15."),
    "split_frozen_far0.20": dict(base="frozen", rule="Split rule: A_min 200; adjacent: D = dχ/0.10 if covered share < 0.7 else ∞; non-adjacent: D = dχ/0.20."),
    "v4_frozen": dict(base="frozen", rule="V4: v2_frozen_c0.10_a200_g0.7, then connected components with forced links between regions whose "
                                          "shared boundary (4-neighbour crack elements) is ≥ 70 % relaxed (min w over the two pixels < 0.5, "
                                          "w = arm d's weight, bundle d_soft_conf.g_none.r_frozen) and unmarked (neither pixel within 2 px "
                                          "of a p_mat ≥ 0.5 node of the frozen bundle's graph); forced links ignore A_min and the guard."),
}
BASE_ID = {"cand": RF.MAPS["cand"], "frozen": RF.MAPS["frozen"]}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def renumber(raw):
    first = {}
    for x in raw:
        first.setdefault(int(x), len(first) + 1)
    return np.array([first[int(x)] for x in raw], np.int64)


def link_matrix(M_, D, el, fn):
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    R = len(D.labels)
    raw = np.arange(R) + 1_000_000
    idx = np.flatnonzero(el)
    if len(idx) >= 2:
        chi = M_.pair_terms(D, el)["chi"]
        M = fn(chi, D.labels[idx])
        np.fill_diagonal(M, 0.0)
        M = np.maximum(M, M.T)
        raw[idx] = fcluster(linkage(squareform(M, checks=False), method="average"), t=1.0, criterion="distance")
    return renumber(raw)


def split_rule(adj, far):
    def fn(chi, labs):
        pos = {int(l): j for j, l in enumerate(labs)}
        M = chi / far
        for (a, b), (gl, cov) in adj.items():
            if a in pos and b in pos and gl > 0:
                ia, ib = pos[a], pos[b]
                M[ia, ib] = M[ib, ia] = (chi[ia, ib] / 0.10) if cov / gl < 0.7 else 1e6
        return M
    return fn


def one(job):
    import cv2
    cv2.setNumThreads(1)
    s, pairs = job
    M_ = RFM.ML()
    S = RF.SHARED / "bundles"
    fr, ca = RFM.read(S / RF.MAPS["frozen"], s), RFM.read(S / RF.MAPS["cand"], s)
    w_path = S / "d_soft_conf.g_none.r_frozen" / f"{s}.npz"
    w = CM.bundle_reader().read_bundle(S / "d_soft_conf.g_none.r_frozen", s)["w"].astype(np.float32)
    descr = RFM.DESCR / f"{s}.npz"
    with np.load(descr) as z:
        Dc = M_.Descriptors(**{k: z[k] for k in z.files})
    tif, isd = RFM.C3 / s / "images" / f"{s}.tif", RFM.C3 / s / "isd" / f"{s}_isd.tiff"
    img = M_.load_rgb(tif)
    Df = M_.describe(fr["s2"], M_.pixel_fields(img, M_.load_isd(isd, img.shape)))
    B = {"cand": (ca, Dc, RFM.s2_adjacency(ca["s1"], ca["s2"], ca["rag"])), "frozen": (fr, Df, RFM.s2_adjacency(fr["s1"], fr["s2"], fr["rag"]))}
    G = {}
    G["v1_cand_c0.10_a200"] = RFM.link_groups(M_, Dc, M_.eligible(Dc, 200), 0.10)
    G["v1_cand_c0.08_a50"] = RFM.link_groups(M_, Dc, M_.eligible(Dc, 50), 0.08)
    for b in ("cand", "frozen"):
        _, D, adj = B[b]
        G[f"v2_{b}_c0.10_a200_g0.7"] = RFM.link_groups(M_, D, M_.eligible(D, 200), 0.10, 0.7, adj)
        for far in (0.15, 0.20):
            G[f"split_{b}_far{far:.2f}"] = link_matrix(M_, D, M_.eligible(D, 200), split_rule(adj, far))
    G["v3_frozen_tier2_c0.06_a200"] = M_.link(Df, 0.06, None, None, "average", 200)
    sh = V4.boundary_shares(fr["s2"], w, RFM.near(fr["mat"]))
    forced = [k for k, (t, v) in sh.items() if t > 0 and v / t >= V4.FORCE]
    G["v4_frozen"] = renumber(V4.components(Df.labels, G["v2_frozen_c0.10_a200_g0.7"], forced))
    src = {"cand": dict(descriptors=f"cached {descr} sha256 {sha(descr)}"),
           "frozen": dict(descriptors=f"material_linking.describe on frozen s2; image {tif} sha256 {sha(tif)}; isd {isd} sha256 {sha(isd)}")}
    files = {}
    for v, g in G.items():
        b = RULES[v]["base"]
        base, D, _ = B[b]
        gid = RFM.apply_lut(base["s2"], D.labels, g).astype(np.int32)
        d = GM / v
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / f"{s}.npz", group_ids=gid, labels=D.labels.astype(np.int64), groups=g.astype(np.int64))
        rec = dict(stem=s, variant=v, rule=RULES[v]["rule"], common=COMMON, base_bundle=str(S / BASE_ID[b] / f"{s}.npz"),
                   base_bundle_sha256=sha(S / BASE_ID[b] / f"{s}.npz"), n_regions=int(len(D.labels)), n_groups=int(g.max()), **src[b],
                   code={p.name: sha(p) for p in (TOOLS / "region_group_maps.py", TOOLS / "region_failure_modes.py", TOOLS / "region_failure_v4.py",
                                                  RFM.LINK / "edge_pipeline" / "material_linking.py")})
        if v == "v4_frozen":
            rec.update(weight_bundle=str(w_path), weight_bundle_sha256=sha(w_path), n_forced_links=len(forced))
        (d / f"{s}.json").write_text(json.dumps(rec, indent=1))
        files[v] = {f"{s}.npz": sha(d / f"{s}.npz"), f"{s}.json": sha(d / f"{s}.json")}
    # read back and relate the pairs
    out = []
    for p in pairs:
        r = dict(image=s, id=p["id"])
        for v in G:
            base = B[RULES[v]["base"]][0]
            with np.load(GM / v / f"{s}.npz") as z:
                gid = z["group_ids"]
            r[f"rel_{v}"] = RF.relation(RF.majority(gid, base["el"], p["A"]), RF.majority(gid, base["el"], p["B"]))
        out.append(r)
    return s, dict(files=files, pairs=out)


def main():
    st = CM.split_table()
    by, diff = {}, {}
    for p in RF.load_pairs():
        by.setdefault(p["image"], []).append(dict(id=p["id"], A=p["A"], B=p["B"]))
    for s in RF.train_stems():
        for p in json.loads((CM.METRICS / "annotations" / f"{s}.json").read_text())["pairs"]:
            if p["type"] == "d" and p["material"] == "different":
                by.setdefault(s, []).append(dict(id=p["id"], A=p["A"], B=p["B"]))
                diff[(s, p["id"])] = "the38" if st[s]["set"] == "draw54" else "the42"
    if sorted(by) != RF.train_stems():
        raise SystemExit("not the 60 train stems")
    with ProcessPoolExecutor(4) as ex:
        res = dict(ex.map(one, sorted(by.items())))
    man = {}
    for v in RULES:
        files = {f: h for s in sorted(res) for f, h in res[s]["files"][v].items()}
        (GM / v / "manifest.json").write_text(json.dumps(dict(variant=v, n_images=len(res), files=files), indent=1, sort_keys=True))
        (GM / v / "RULE.md").write_text(f"# {v}\n\nBase: {RULES[v]['base']} regions ({BASE_ID[RULES[v]['base']]}).\n\n{RULES[v]['rule']}\n\n{COMMON}\n\n"
                                        "Registered: METRICS.md, Region building and linking, addendum \"group maps for the 60 train images\". "
                                        "Train images only; analysis output, not a bundle.\n")
        man[v] = dict(manifest=sha(GM / v / "manifest.json"), rule_md=sha(GM / v / "RULE.md"))
    rel = {(s, r["id"]): r for s, v in res.items() for r in v["pairs"]}
    P, col, dpass, w, n = RR.load()
    for p in P:
        p.update({k: v for k, v in rel[(p["image"], p["id"])].items() if k.startswith("rel_")})
    # checks against the earlier in-memory variants
    prev = {"v1_cand_c0.10_a200": "V1 c0.1 a200", "v1_cand_c0.08_a50": "V1 c0.08 a50", "v2_cand_c0.10_a200_g0.7": "V2 c0.1 a200 guard0.7",
            "v3_frozen_tier2_c0.06_a200": "V3 frozen + link"}
    chk = {v: sum(p[f"rel_{v}"] != p[f"rel_{o}"] for p in P) for v, o in prev.items()}
    v4j = json.loads((RF.OUT / "v4.json").read_text())["variants"]
    i213 = [p for p in P if p["kind"] == "i" and p["rel_candlink"] == "different" and p["cross_candlink"] == "other"]
    G = json.loads((RF.OUT / "guard_diffmat.json").read_text())
    gp = {(q["image"], q["id"]): q for q in G["pairs"]}
    a0 = RR.acc(P, "candlink")
    L = ["# Group maps for the 60 train images: proxy prediction and different-material d-pair guard (information)", "",
         f"Read-back checks vs the earlier in-memory relations (pairs differing): {chk}.", "",
         "| variant | base | accuracy i / m / d (%) | Δacc vs candlink i / m / d | est. Δsplit / Δlong-range vs frozen | vs candlink | m pairs in one group | "
         "different-material d in one group (of 40) | 'other'-split i rejoined (of 213) | manifest SHA-256 |", "|---|---|---|---|---|---|---|---|---|---|"]
    J = {}
    for v in ["frozen", "candlink"] + list(RULES):
        a = RR.acc(P, v)
        s0, l0 = RR.est(P, "frozen", v, dpass, w)
        s1, l1 = RR.est(P, "candlink", v, dpass, w)
        msame = sum(p["kind"] == "m" and p[f"rel_{v}"] == "same" for p in P)
        dsame = sum((rel[k][f"rel_{v}"] if v in RULES else gp[k][f"rel_{v}"]) == "same" for k in diff)
        rj = sum(p[f"rel_{v}"] == "same" for p in i213)
        J[v] = dict(acc=a, ds_fr=s0, dl_fr=l0, ds_cl=s1, dl_cl=l1, m_same=msame, diffmat_same=dsame, i213=rj, **man.get(v, {}))
        L.append(f"| {v} | {RULES[v]['base'] if v in RULES else '–'} | {a['i']:.1f} / {a['m']:.1f} / {a['d_R']:.1f} | "
                 f"{a['i'] - a0['i']:+.1f} / {a['m'] - a0['m']:+.1f} / {a['d_R'] - a0['d_R']:+.1f} | {s0:+.2f} / {l0:+.2f} | {s1:+.2f} / {l1:+.2f} | {msame} | "
                 f"{dsame} ({100 * dsame / len(diff):.1f} %) | {rj} | {man[v]['manifest'][:16] if v in man else '–'} |")
    for v in ("v2_frozen_c0.10_a200_g0.7", "v4_frozen"):
        o = v4j["V2 frozen" if v.startswith("v2") else "V4 frozen"]
        L.append("")
        L.append(f"Check {v} vs the V4 run: m in one group {J[v]['m_same']} vs {o['m_same']}; diff-material {J[v]['diffmat_same']} vs {o['diffmat_same']}; "
                 f"i213 {J[v]['i213']} vs {o['i213_rejoined']}; d acc {J[v]['acc']['d_R']:.2f} vs {o['acc']['d_R']:.2f}.")
    (GM / "summary.json").write_text(json.dumps(dict(variants=J, checks=chk), indent=1, default=float))
    (GM / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
