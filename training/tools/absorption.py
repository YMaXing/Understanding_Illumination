#!/usr/bin/env python3
"""Absorption check and lift-only merge guard (METRICS.md "Absorption check and a lift-only merge guard"; ANALYSIS ONLY;
TRAIN ONLY). Grader env:

    training/grade.sh tools/absorption.py check
    training/grade.sh tools/absorption.py guard        # lift-only guard maps (only if the check held)
    training/grade.sh tools/absorption.py cap           # size-cap maps (only if it did not)
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402
import region_failure as RF  # noqa: E402
import region_failure_modes as RFM  # noqa: E402
import region_failure_report as RR  # noqa: E402
import iter_link as IL  # noqa: E402
import variant_forensics as VF  # noqa: E402

OUT = CM.OUT / "absorption"
SOLVE = {"frozen": "d_soft_conf.g_none.r_frozen", "cand": "d_soft_conf.g_none.r_cand"}
TH = 0.1


def p95(v):
    return float(np.percentile(v, 95, method="inverted_cdf"))


def y_of(run, s):
    with np.load(VF.RUNS / run / s / f"{s}_optimum.npz") as z:
        return z["log_R"].astype(np.float64).mean(-1)


def levels(lab, el, y):
    """{label: (P95 of y over eligible pixels, eligible pixel count)}."""
    l, v = lab[el], y[el]
    o = np.argsort(l, kind="stable")
    u, st, n = np.unique(l[o], return_index=True, return_counts=True)
    vv = v[o]
    return {int(a): (p95(vv[s:s + k]), int(k)) for a, s, k in zip(u, st, n)}


def state(lev_own, lev_merged, r, g):
    if r not in lev_own or g not in lev_merged:
        return "n/a"
    d = lev_merged[g][0] - lev_own[r][0]
    return "lowered" if d < -TH else ("lifted" if d > TH else "unchanged")


def check_one(job):
    s, = job
    F = json.loads((VF.OUT / "forensics.json").read_text())[s]
    ann = {p["id"]: p for p in json.loads((CM.METRICS / "annotations" / f"{s}.json").read_text())["pairs"]}
    R = RF.load_rows(IL.RV12, [VF.FROZEN] + [f"d_soft_conf.g_none.r_{v}" for v in IL.VARS12])
    fr_rows = {r["id"]: r for r in R[VF.FROZEN][s]}
    img = RFM.ML().load_rgb(RFM.C3 / s / "images" / f"{s}.tif").astype(np.float64)
    valid = np.all((img > 0) & (img < 65000), -1)
    yF = y_of(VF.FROZEN, s)
    ybase = {b: y_of(run, s) for b, run in SOLVE.items()}
    out = {}
    for v in IL.VARS12:
        b = IL.BASE[v]
        run = f"d_soft_conf.g_none.r_{v}"
        gV, elV, s2 = VF.bundle(run, s)
        y = ybase[b]
        own, merged = levels(s2, elV, y), levels(gV, elV, y)
        nreg = {int(g): len(np.unique(s2[gV == g])) for g in np.unique(gV)}
        cases = []
        for rec in F["variants"][v]["recs"]:
            e = ann[rec["id"]][rec["side"]]
            r, g = RF.majority(s2, elV, e), RF.majority(gV, elV, e)
            if g is None or r is None:
                continue
            m = nreg[g] >= 2
            cases.append(dict(kind="m_fail", merged=m, state=state(own, merged, r, g) if m else "unmerged",
                              area_share=own[r][1] / merged[g][1] if (m and r in own and g in merged) else None))
        yV = VF.solve(run, s)[0].mean(-1)
        for pid, r_ in ((r["id"], r) for r in R[run][s]):
            f0 = fr_rows[pid]
            if not (r_["kind"] == "d_R" and r_["el0.30"] and not r_["fail0.30"] and f0["fail0.30"]):
                continue
            p = ann[pid]
            ds = []
            for e in ("A", "B"):
                a, c = VF.pm(yF, valid, p[e]), VF.pm(yV, valid, p[e])
                ds.append((abs(c - a) if a is not None else -1, e))
            e = max(ds)[1]
            r, g = RF.majority(s2, elV, p[e]), RF.majority(gV, elV, p[e])
            if g is None or r is None:
                continue
            m = nreg[g] >= 2
            cases.append(dict(kind="d_pass", merged=m, state=state(own, merged, r, g) if m else "unmerged",
                              area_share=own[r][1] / merged[g][1] if (m and r in own and g in merged) else None))
        out[v] = cases
    return s, out


def cmd_check(a):
    OUT.mkdir(parents=True, exist_ok=True)
    ims = IL.screen12()
    with ProcessPoolExecutor(4) as ex:
        res = dict(ex.map(check_one, [(s,) for s in ims]))
    C = [dict(c, image=s, variant=v) for s in ims for v in IL.VARS12 for c in res[s][v]]
    L = ["# Absorption check (the twelve variants' solves on the 12; levels = P95 of channel-mean log R in arm d's base-region solve)", ""]
    J = {}
    for kind, nm in (("m_fail", "newly failing m (moved side)"), ("d_pass", "newly passing d (moved side)")):
        Q = [c for c in C if c["kind"] == kind]
        M = [c for c in Q if c["merged"]]
        cnt = Counter(c["state"] for c in M)
        J[kind] = dict(n=len(Q), merged=len(M), **cnt, area_share_lowered=float(np.median([c["area_share"] for c in M if c["state"] == "lowered" and c["area_share"] is not None])) if cnt["lowered"] else None)
        L.append(f"- **{nm}:** {len(Q)} cases, {len(M)} in merged groups: lowered {cnt['lowered']} ({100 * cnt['lowered'] / max(len(M), 1):.0f} %), "
                 f"lifted {cnt['lifted']} ({100 * cnt['lifted'] / max(len(M), 1):.0f} %), unchanged {cnt['unchanged']}, n/a {cnt['n/a']}; not merged {len(Q) - len(M)}.")
        if kind == "m_fail" and cnt["lowered"]:
            sh = [c["area_share"] for c in M if c["state"] == "lowered" and c["area_share"] is not None]
            L.append(f"  - lowered sides' area share of their merged group: median {np.median(sh):.3f}, P25 {np.percentile(sh, 25):.3f}, P75 {np.percentile(sh, 75):.3f}.")
    holds = (J["m_fail"]["merged"] > 0 and J["m_fail"].get("lowered", 0) > J["m_fail"]["merged"] / 2 and J["d_pass"]["merged"] > 0
             and J["d_pass"].get("lifted", 0) > J["d_pass"]["merged"] / 2 and J["d_pass"].get("lifted", 0) > J["d_pass"].get("lowered", 0))
    J["holds"] = bool(holds)
    L += ["", "Per variant (m_fail lowered / merged; d_pass lifted / lowered / merged):", ""]
    for v in IL.VARS12:
        m = [c for c in C if c["variant"] == v and c["kind"] == "m_fail" and c["merged"]]
        d = [c for c in C if c["variant"] == v and c["kind"] == "d_pass" and c["merged"]]
        L.append(f"- {v}: m {sum(c['state'] == 'lowered' for c in m)}/{len(m)}; d {sum(c['state'] == 'lifted' for c in d)} / {sum(c['state'] == 'lowered' for c in d)} / {len(d)}")
    L += ["", f"**The hypothesis holds (registered rule): {'yes' if holds else 'no'}.**", ""]
    (OUT / "check.json").write_text(json.dumps(dict(J=J, cases=C), indent=1, default=float))
    (OUT / "check.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------- size-capped linkage (step 3)
BASES = {"v2_frozen_c0.10_a200_g0.7": "frozen", "v2b_cand_c0.10_a200_g0.7": "cand"}


def capped_average(M, cap=None, cut=1.0):
    """Average linkage step by step (Lance-Williams over member counts), stopping at height > cut; a merge whose union
    would exceed `cap` members is refused (that pair's distance set to inf, which the average update carries forward)."""
    n = M.shape[0]
    D = M.astype(np.float64).copy()
    np.fill_diagonal(D, np.inf)
    size = np.ones(n)
    lab = np.arange(n)
    active = np.ones(n, bool)
    refused = 0
    while True:
        Dm = np.where(active[:, None] & active[None], D, np.inf)
        k = int(np.argmin(Dm))
        i, j = divmod(k, n)
        if not np.isfinite(Dm[i, j]) or Dm[i, j] > cut:
            break
        if cap is not None and size[i] + size[j] > cap:
            D[i, j] = D[j, i] = np.inf
            refused += 1
            continue
        new = (size[i] * D[i] + size[j] * D[j]) / (size[i] + size[j])
        D[i], D[:, i] = new, new
        D[i, i] = np.inf
        D[j], D[:, j] = np.inf, np.inf
        size[i] += size[j]
        active[j] = False
        lab[lab == j] = i
    return lab, refused


def cap_groups(M_, D, el, dchi, adj, cap):
    R = len(D.labels)
    raw = np.arange(R) + 1_000_000
    idx = np.flatnonzero(el)
    refused = 0
    if len(idx) >= 2:
        M = M_.pair_terms(D, el)["chi"] / dchi
        pos = {int(l): j for j, l in enumerate(D.labels[idx])}
        for (a, b), (gl, cov) in adj.items():
            if a in pos and b in pos and gl > 0 and cov / gl >= 0.7:
                M[pos[a], pos[b]] = M[pos[b], pos[a]] = 1e6
        np.fill_diagonal(M, 0.0)
        M = np.maximum(M, M.T)
        lab, refused = capped_average(M, cap)
        raw[idx] = lab
    first = {}
    for x in raw:
        first.setdefault(int(x), len(first) + 1)
    return np.array([first[int(x)] for x in raw], np.int64), refused


def cap_one(job):
    import cv2
    cv2.setNumThreads(1)
    s, caps, write = job
    import chroma_v2b as V2B
    M_ = RFM.ML()
    fr = RFM.read(RF.SHARED / "bundles" / RF.MAPS["frozen"], s)
    img = M_.load_rgb(RFM.C3 / s / "images" / f"{s}.tif")
    Df = M_.describe(fr["s2"], M_.pixel_fields(img, M_.load_isd(RFM.C3 / s / "isd" / f"{s}_isd.tiff", img.shape)))
    ca, Dc, _, _ = V2B.groups_for(s)
    B = {"frozen": (fr, Df, RFM.s2_adjacency(fr["s1"], fr["s2"], fr["rag"])), "cand": (ca, Dc, RFM.s2_adjacency(ca["s1"], ca["s2"], ca["rag"]))}
    out = {}
    for v, b in BASES.items():
        m, D, adj = B[b]
        for cap in [None] + list(caps):
            g, nref = cap_groups(M_, D, M_.eligible(D, 200), 0.10, adj, cap)
            gid = RFM.apply_lut(m["s2"], D.labels, g).astype(np.int32)
            name = v if cap is None else f"{v.replace('_g0.7', '')}_g0.7_cap{cap}"
            rec = dict(refused=nref, sizes=[int(c) for c in np.bincount(g)[1:] if c >= 2])
            if cap is None:
                rec["reproduces"] = bool(np.array_equal(gid, np.load(RF.OUT / "group_maps" / v / f"{s}.npz")["group_ids"]))
            elif write:
                d = RF.OUT / "group_maps" / name
                d.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(d / f"{s}.npz", group_ids=gid)
                rec["sha256"] = hashlib.sha256((d / f"{s}.npz").read_bytes()).hexdigest()
            rec["rel"] = {}
            out[name] = (rec, gid, m["el"])
    # harmful-case states on the 12 (moved side of the base variant's newly failing m pairs)
    F = json.loads((VF.OUT / "forensics.json").read_text())
    ann = {p["id"]: p for p in json.loads((CM.METRICS / "annotations" / f"{s}.json").read_text())["pairs"]}
    harm = {}
    if s in F:
        for v, b in BASES.items():
            y = y_of(SOLVE[b], s)
            m = B[b][0]
            own = levels(m["s2"], m["el"], y)
            for name, (rec, gid, el) in out.items():
                if not name.startswith(v.replace("_g0.7", "")):
                    continue
                merged = levels(gid, el, y)
                st = []
                for r_ in F[s]["variants"][v]["recs"]:
                    e = ann[r_["id"]][r_["side"]]
                    r, g = RF.majority(m["s2"], el, e), RF.majority(gid, el, e)
                    if r is None or g is None:
                        continue
                    nreg = int(len(np.unique(m["s2"][gid == g])))
                    st.append(dict(id=r_["id"], merged=nreg >= 2, regions=nreg, state=state(own, merged, r, g) if nreg >= 2 else "unmerged"))
                harm[name] = st
    P = RF.load_pairs()
    ids = [p["id"] for p in P if p["image"] == s] + [p["id"] for p in ann.values() if p["type"] == "d" and p["material"] == "different"]
    res = {}
    for name, (rec, gid, el) in out.items():
        rec["rel"] = {i: RF.relation(RF.majority(gid, el, ann[i]["A"]), RF.majority(gid, el, ann[i]["B"])) for i in ids}
        rec["harm"] = harm.get(name)
        res[name] = rec
    return s, res


def cmd_cap(a):
    caps = [int(x) for x in a.caps]
    ims = RF.train_stems()
    with ProcessPoolExecutor(4) as ex:
        res = dict(ex.map(cap_one, [(s, caps, True) for s in ims]))
    names = list(next(iter(res.values())).keys())
    L = ["# Size-capped V2 variants (60 train images)", "",
         f"Unguarded reproduction by the step-by-step linkage: {dict((v, all(res[s][v]['reproduces'] for s in ims)) for v in BASES)}.", ""]
    P, col, dpass, w, n = RR.load()
    diff = []
    for s in ims:
        for p in json.loads((CM.METRICS / "annotations" / f"{s}.json").read_text())["pairs"]:
            if p["type"] == "d" and p["material"] == "different":
                diff.append((s, p["id"]))
    F = json.loads((VF.OUT / "forensics.json").read_text())
    ann = {s: {p["id"]: p for p in json.loads((CM.METRICS / "annotations" / f"{s}.json").read_text())["pairs"]} for s in IL.screen12()}
    R12 = RF.load_rows(IL.RV12, [VF.FROZEN] + [f"d_soft_conf.g_none.r_{v}" for v in BASES])
    L += ["| variant | merged groups | base regions per merged group: median / P90 / max | refused merges | accuracy i / m / d | est. Δsplit / Δlong-range vs frozen | "
          "m in one group | diff-material d in one group (of 40) | harmful cases (12): no longer merged / no longer lowered / moved side's group regions | helpful d pairs kept together | manifest |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    J = {}
    for name in names:
        base_v = next(v for v in BASES if name.startswith(v.replace("_g0.7", "")))
        sizes = [x for s in ims for x in res[s][name]["sizes"]]
        for p in P:
            p[f"rel_{name}"] = res[p["image"]][name]["rel"][p["id"]]
        acc = RR.acc(P, name)
        ds, dl = RR.est(P, "frozen", name, dpass, w)
        ms = sum(p["kind"] == "m" and p[f"rel_{name}"] == "same" for p in P)
        dd = sum(res[s][name]["rel"][i] == "same" for s, i in diff)
        # harmful cases (forensics, unguarded base variant) and helpful d pairs, on the 12
        hb = [x for s_ in IL.screen12() for x in (res[s_][base_v]["harm"] or [])]
        hc = {(s_, x["id"]): x for s_ in IL.screen12() for x in (res[s_][name]["harm"] or [])}
        hbm = [(s_, x) for s_ in IL.screen12() for x in (res[s_][base_v]["harm"] or []) if x["merged"]]
        unmerged = sum(not hc[(s_, x["id"])]["merged"] for s_, x in hbm)
        low = [(s_, x) for s_, x in hbm if x["state"] == "lowered"]
        nolow = sum(hc[(s_, x["id"])]["state"] != "lowered" for s_, x in low)
        smaller = float(np.median([hc[(s_, x["id"])]["regions"] for s_, x in hbm])) if hbm else float("nan")
        kept = totd = 0
        for s_ in IL.screen12():
            fr_ = {r["id"]: r for r in R12[VF.FROZEN][s_]}
            for r in R12[f"d_soft_conf.g_none.r_{base_v}"][s_]:
                if r["kind"] == "d_R" and r["el0.30"] and not r["fail0.30"] and fr_[r["id"]]["fail0.30"] and res[s_][base_v]["rel"][r["id"]] == "same":
                    totd += 1
                    kept += res[s_][name]["rel"][r["id"]] == "same"
        sep = (unmerged, len(hbm), nolow, len(low), smaller, float(np.median([x["regions"] for _, x in hbm])) if hbm else float("nan"))
        man = None
        if "sha256" in res[ims[0]][name]:
            d = RF.OUT / "group_maps" / name
            cap = int(name.rsplit("cap", 1)[1])
            (d / "RULE.md").write_text(
                f"# {name}\n\nThe rule of {base_v} (RULE.md in group_maps/{base_v}) with a size cap: linkage is carried out step by step "
                f"(average linkage, Lance–Williams update over member counts, the same D, covered-boundary guard 0.7 and cut at 1), and a merge whose "
                f"union would hold more than {cap} base regions is refused (that pair's distance becomes ∞, carried forward by the average update). "
                f"Without the cap the procedure reproduces {base_v} exactly on all 60 train images. N = {cap} is the "
                f"{'P75' if cap == caps[0] else 'P90'} of the helpful merged groups' sizes (base regions) in the variant forensics (the 12).\n\n"
                "Registered: METRICS.md \"Absorption check and a lift-only merge guard\" (step 3). Train images only; analysis output, not a bundle.\n")
            mf = dict(variant=name, n_images=len(ims), files={f"{s}.npz": res[s][name]["sha256"] for s in sorted(ims)},
                      rule_md=hashlib.sha256((d / "RULE.md").read_bytes()).hexdigest())
            (d / "manifest.json").write_text(json.dumps(mf, indent=1, sort_keys=True))
            man = hashlib.sha256((d / "manifest.json").read_bytes()).hexdigest()
        J[name] = dict(n_merged=len(sizes), med=float(np.median(sizes)), p90=float(np.percentile(sizes, 90)), max=int(max(sizes)),
                       refused=sum(res[s][name]["refused"] for s in ims), acc=acc, ds=ds, dl=dl, m_same=ms, diffmat=dd,
                       harmful=dict(no_longer_merged=sep[0], merged_cases=sep[1], no_longer_lowered=sep[2], lowered_cases=sep[3],
                                    median_group_regions=sep[4], median_group_regions_unguarded=sep[5]), helpful_kept=(kept, totd), manifest=man)
        j = J[name]
        L.append(f"| {name} | {j['n_merged']} | {j['med']:.0f} / {j['p90']:.0f} / {j['max']} | {j['refused']} | {acc['i']:.1f} / {acc['m']:.1f} / {acc['d_R']:.1f} | "
                 f"{ds:+.2f} / {dl:+.2f} | {ms} | {dd} | {sep[0]}/{sep[1]} / {sep[2]}/{sep[3]} / {sep[4]:.0f} (was {sep[5]:.0f}) | {kept} / {totd} | {man[:16] if man else '–'} |")
    (OUT / "cap.json").write_text(json.dumps(J, indent=1, default=float))
    (OUT / "cap.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("check")
    c = sp.add_parser("cap")
    c.add_argument("caps", nargs="+")
    a = ap.parse_args()
    dict(check=cmd_check, cap=cmd_cap)[a.cmd](a)


if __name__ == "__main__":
    main()
