"""Linking-test variants on configuration 3's regions, every val image (development data; information only; no solve;
read-only on every cache). edge_pipeline env:

    <Project>/codebase/edge_pipeline/run.sh <abs path of this file>

Per val image (pipeline_study/eval/stage6/results.json scope val; split100.json must say val): configuration 3's bundle is
rebuilt in memory from a shadow workdir of read-only symlinks to the stored stages (codebase/training/outputs/phase7m/M/
batch_cfg3/<stem>; tools/e2e_optimum.py redirect) and must equal the stored bundle (content hash), else stop. The stored
workdir's listing (path, size, mtime) is compared before and after.

The link test is regions_v5.ratio_link's (Phase 8e Part D; tau_c 2.0, same-light tolerance 0.1, the material-boundary
guard), with d = max(max(D_mu, D_tg) / tau_c, light), light = min(|dpar| / 0.1, shadow), s = (darker − brighter) along the
pair's mean ISD, rho = the image's ratio (rho cache). Only the shadow (size) term changes:
  a  control      shadow = |s − rho| / delta                                   (passes iff s in [rho − delta, rho + delta])
  b  direction    no size test: light = 0 (the perpendicular colour test D_mu, texture D_tg and the guard stay)
  c  one-sided    shadow = |s − (lo + hi)/2| / ((hi − lo)/2), lo = rho − delta, hi = −m  (passes iff s in [lo, hi]); an
                  empty interval (lo > hi) never passes
delta in {0.2, 0.3, 0.5}, m in {0.3, 0.5, 1.0}, linkage average (as now) and complete; (b) has no delta.
An image whose rho is undefined gets no links under a and c (as ratio_link); b does not use rho.
Gate per image: a, delta 0.5, average = ratio_link at the policy defaults, exactly.

Per setting: annotated material pairs (m; and b, reported apart) whose two patch regions (majority label in the patch, as
Phase 8e) differ but end in one group ("false links"), lightness-like when the Study 1 angle class is "lightness"
(labels.angle_classes: folded angle between the pair's log-RGB difference and the ISD <= 15 deg); same-material distant
pairs (d_R) whose patch regions differ but end in one group (recall; pairs already in one region counted apart).
amir_adnan_023: largest tread group (of the 99 tread / riser regions of the stairs diagnostic) and the number of groups holding
tread regions; sunlit x shaded tread unit pairs still apart by first failing condition (ratio = the variant's light term,
perpendicular, texture, linkage, other (guard)).
taiwei_cui_084 is run and reported separately, never pooled. Writes <Project>/report_assets/review/linking_variants/.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import csv
import dataclasses
import json
import os
import shutil
import sys
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stairs023_common as SC  # noqa: E402  (paths; the stairs masks for amir_adnan_023)

TOOLS = SC.CB / "edge_pipeline" / "tools"
sys.path.insert(0, str(SC.CB / "edge_pipeline"))
sys.path.insert(0, str(TOOLS))
import e2e_optimum as E2E  # noqa: E402
from phase8a_linking import d_kind  # noqa: E402
from edge_pipeline import config as CF  # noqa: E402
from edge_pipeline import labels as LB  # noqa: E402
from edge_pipeline import linking as LK  # noqa: E402
from edge_pipeline import pipeline as PL  # noqa: E402
from edge_pipeline import region_eval as RV  # noqa: E402
from edge_pipeline import regions as RE  # noqa: E402
from edge_pipeline import regions_v5 as R5  # noqa: E402
from edge_pipeline import writer as WR  # noqa: E402

OUT = PP.root("report_assets") / "review" / "linking_variants"
BATCH = SC.CB / "training" / "outputs" / "phase7m" / "M" / "batch_cfg3"
EXCL = "taiwei_cui_084"
DELTAS = (0.2, 0.3, 0.5)
MS = (0.3, 0.5, 1.0)
LINKS = ("average", "complete")
STAGES = ("images", "isd", "det", "probe", "geom", "export", "bundle_v1", "rho", "cscores", "regions")


def settings():
    out = []
    for lk in LINKS:
        out += [dict(key=f"a_d{dl:g}_{lk}", var="a", delta=dl, m=None, link=lk) for dl in DELTAS]
        out.append(dict(key=f"b_{lk}", var="b", delta=None, m=None, link=lk))
        out += [dict(key=f"c_d{dl:g}_m{m:g}_{lk}", var="c", delta=dl, m=m, link=lk) for dl, m in product(DELTAS, MS)]
    return out


def listing(root):
    out = {}
    for dp, _, fn in os.walk(root, followlinks=False):
        for f in fn:
            p = Path(dp) / f
            st = p.lstat()
            out[str(p.relative_to(root))] = (st.st_size, st.st_mtime_ns)
    return out


def region_of_units(units, s2):
    reg = np.zeros(int(units.max()) + 1, np.int64)
    reg[units.ravel()] = s2.ravel()
    return reg


def val_images():
    r = json.loads((SC.PS / "eval" / "stage6" / "results.json").read_text())
    val = list(r["scopes"]["val"]["images"])
    sp = {x["stem"]: x["split"] for x in json.loads((SC.CB / "metrics" / "splits" / "split100.json").read_text())["images"]}
    bad = [s for s in val if sp.get(s) != "val"]
    if bad:
        raise SystemExit(f"not val in split100.json: {bad}")
    return val


def set_names(stems):
    """Each image's set name, resolved before any redirect (the redirect patches the lookups set_of uses); unknown -> e2e,
    as tools/e2e_optimum.py does."""
    from edge_pipeline.aux_inputs import set_of
    out = {}
    for s in stems:
        try:
            out[s] = set_of(s)
        except KeyError:
            out[s] = "e2e"
    return out


def image(stem, setname):
    W = BATCH / stem
    before = listing(W)
    S = OUT / "work" / "shadow" / stem
    if S.exists():
        shutil.rmtree(S)
    S.mkdir(parents=True)
    for k in STAGES:
        (S / k).symlink_to(W / k)
    P = E2E.paths(S, stem, "cfg3")
    E2E.redirect(P, stem, setname)
    import cv2
    cv2.setNumThreads(1)
    pinned = json.loads(E2E.PINNED.read_text())
    if stem not in pinned["npz_sha256"]:
        raise SystemExit(f"{stem}: not in the pinned contour-score manifest")
    cfg = CF.load(E2E.CONFIG_C3)
    run = PL.run(cfg, setname, stem)
    rb = OUT / "work" / "bundle_rebuild" / stem
    if rb.exists():
        shutil.rmtree(rb)
    WR.bundle_from_run(run, cfg, created=E2E.CREATED_C3).write(rb)
    ch = json.loads((rb / f"{stem}.json").read_text())["content_hash"]
    cs = json.loads((W / "bundle" / f"{stem}.json").read_text())["content_hash"]
    if ch != cs:
        raise SystemExit(f"{stem}: configuration 3's bundle does not reproduce ({ch[:12]} vs {cs[:12]})")
    prm = cfg.policy.regions.builder
    o = run.regions
    units, s2 = o.s1, o.s2
    from edge_pipeline import adapters as AD
    ev, _, _ = AD.load(setname, stem, w_min=cfg.policy.weight.w_min)
    im, mat, occ, sky = PL.region_inputs(setname, stem, ev, run.graph, prm)
    from edge_pipeline.regions_v4 import load_rho
    rho = float(load_rho(stem)["rho"])
    base = RE.prepare(units, mat, occ, im, prm, False, None)["base"]
    N = LK.nodes(units, im, prm, base, {k: base[k].idx for k in base})
    ids = np.flatnonzero(N.linkable)
    U, L = N.isd[ids], N.level[ids]
    nn = U[:, None, :] + U[None, :, :]
    nn = nn / np.maximum(np.linalg.norm(nn, axis=-1, keepdims=True), 1e-12)
    dpar = (nn * (L[:, None, :] - L[None, :, :])).sum(-1)
    s = np.where(L.mean(1)[:, None] <= L.mean(1)[None, :], dpar, -dpar)
    reg_u = region_of_units(units, s2)
    C = dict(stem=stem, setname=setname, prm=prm, o=o, units=units, s2=s2, im=im, base=base, rho=rho, ids=ids, dpar=dpar, s=s,
             dmu=LK.pairwise_dmu(N, ids, prm), dtg=LK.pairwise_dtg(N, ids, prm.floor), reg_u=reg_u, rid=reg_u[ids],
             cannot=LK.cannot_regions(o.rag, reg_u), K=int(units.max()), nreg=int(s2.max()))
    # pairs
    ann, _ = LB.v11_file(stem)
    P2 = []
    for p in ann["pairs"]:
        ty = d_kind(p) if p["type"] == "d" else p["type"]
        if ty not in ("m", "b", "d_R"):
            continue
        q = LB.q_from_v11(p, stem)
        ra = RV.end_label(s2, int(round(float(q["a_row"]))), int(round(float(q["a_col"]))), int(q["half_a"]))
        rb_ = RV.end_label(s2, int(round(float(q["b_row"]))), int(round(float(q["b_col"]))), int(q["half_b"]))
        P2.append(dict(t=q["t"], id=p["id"], type=ty, q=q, ra=ra, rb=rb_))
    ang = LB.angle_classes(setname, stem, [x for x in P2 if x["type"] in ("m", "b")])
    for x in P2:
        x["cls"] = ang.get(x["t"], (None, None))[1]
    C["pairs"] = P2
    C["listing_ok"] = before == listing(W)
    if not C["listing_ok"]:
        raise SystemExit(f"{stem}: the stored workdir changed")
    return C


def light_of(C, st):
    """The light term (unit pairs) for one setting; None where the shadow branch is disabled."""
    prm, s, rho = C["prm"], C["s"], C["rho"]
    same = np.abs(C["dpar"]) / prm.link_dpar_same
    if st["var"] == "b":
        return np.zeros_like(s)
    if not np.isfinite(rho):
        return None                                  # as ratio_link: no links at all
    if st["var"] == "a":
        shadow = np.abs(s - rho) / st["delta"]
    else:
        lo, hi = rho - st["delta"], -st["m"]
        shadow = np.full_like(s, np.inf) if lo > hi else np.abs(s - (lo + hi) / 2) / max((hi - lo) / 2, 1e-12)
    return np.minimum(same, shadow)


def run_setting(C, st):
    prm, nreg = C["prm"], C["nreg"]
    light = light_of(C, st)
    if light is None or len(C["ids"]) < 2:
        return np.arange(nreg + 1, dtype=np.int32), dict(links_used=0, no_rho=light is None), None
    d = np.maximum(np.maximum(C["dmu"], C["dtg"]) / prm.link_tau_c, light)
    d = np.maximum(d, d.T)
    np.fill_diagonal(d, 0.0)
    ug = LK.cluster(C["ids"], d, C["K"], st["link"], 1.0)
    rg, info = LK.guarded_groups(nreg, LK.region_links(C["ids"], d, ug, C["reg_u"]), 1, C["cannot"])
    return rg, info, dict(d=d, light=light, ug=ug[C["ids"]])


def pair_counts(C, rg):
    out = dict(m_total=0, m_apart_regions=0, m_same_region=0, m_false=0, m_false_lightness=0, m_false_ids=[],
               b_apart_regions=0, b_false=0, dR_total=0, dR_apart_regions=0, dR_same_region=0, dR_joined=0, dR_joined_ids=[])
    for x in C["pairs"]:
        ok = x["ra"] > 0 and x["rb"] > 0
        apart = ok and x["ra"] != x["rb"]
        joined = apart and rg[x["ra"]] == rg[x["rb"]]
        if x["type"] == "m":
            out["m_total"] += 1
            out["m_apart_regions"] += int(apart)
            out["m_same_region"] += int(ok and not apart)
            if joined:
                out["m_false"] += 1
                out["m_false_lightness"] += int(x["cls"] == "lightness")
                out["m_false_ids"].append(dict(t=x["id"], cls=x["cls"]))
        elif x["type"] == "b":
            out["b_apart_regions"] += int(apart)
            out["b_false"] += int(joined)
        else:
            out["dR_total"] += 1
            out["dR_apart_regions"] += int(apart)
            out["dR_same_region"] += int(ok and not apart)
            if joined:
                out["dR_joined"] += 1
                out["dR_joined_ids"].append(x["id"])
    return out


def stairs_prep(C):
    """amir_adnan_023: tread regions and the sunlit / shaded unit classes of the stairs diagnostic."""
    st = SC.OUT / "work" / "regions.npz"
    z = np.load(st)
    assert np.array_equal(z["s2"], C["s2"]) and np.array_equal(z["s1"], C["units"]), "amir_adnan_023 regions differ from the stairs diagnostic"
    tread = [int(x) for x in z["tread"]]
    ref = np.load(SC.OUT / "step4_masks_input_reference.npz")
    litI, shdI = ref["lit_tread_input"], ref["shaded_tread_input"]
    K, ids, units = C["K"], C["ids"], C["units"]
    nl = np.bincount(units.ravel(), weights=litI.ravel().astype(float), minlength=K + 1)[ids]
    ns = np.bincount(units.ravel(), weights=shdI.ravel().astype(float), minlength=K + 1)[ids]
    tu = nl + ns
    ucls = np.where(~np.isin(C["rid"], tread) | (tu < 30), 0, np.where(nl >= 0.8 * tu, 1, np.where(ns >= 0.8 * tu, 2, 0)))
    li, si = np.nonzero((ucls[:, None] == 1) & (ucls[None, :] == 2))
    return dict(tread=tread, li=li, si=si)


def stairs_view(C, T, rg, aux):
    sizes = {}
    for r in T["tread"]:
        sizes[int(rg[r])] = sizes.get(int(rg[r]), 0) + 1
    out = dict(largest_tread_group=max(sizes.values()), n_tread_groups=len(sizes), first_failing={}, pairs=len(T["li"]))
    if aux is None:
        return out
    prm, rid = C["prm"], C["rid"]
    sym = lambda m: np.maximum(m, m.T)
    fr, fp, ft = sym(aux["light"]) > 1.0, sym(C["dmu"]) / prm.link_tau_c > 1.0, sym(C["dtg"]) / prm.link_tau_c > 1.0
    ug = aux["ug"]
    apart = 0
    for a, b in zip(T["li"], T["si"]):
        if rg[rid[a]] == rg[rid[b]]:
            continue
        apart += 1
        c = ("ratio" if fr[a, b] else "perpendicular" if fp[a, b] else "texture" if ft[a, b] else
             "linkage" if ug[a] != ug[b] else "other (guard)")
        out["first_failing"][c] = out["first_failing"].get(c, 0) + 1
    out["apart"] = apart
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    val = val_images()
    ST = settings()
    per = {}
    meta = {}
    sets = set_names(val)
    print("sets:", sets, flush=True)
    for stem in val:
        C = image(stem, sets[stem])
        gate_rg, _ = R5.ratio_link(C["units"], C["s2"], C["o"].rag, C["im"], dataclasses.replace(C["prm"], link=True), C["base"], C["rho"])
        rg_a, _, _ = run_setting(C, dict(var="a", delta=C["prm"].link_delta, m=None, link=C["prm"].link_method))
        if not np.array_equal(gate_rg, rg_a):
            raise SystemExit(f"{stem}: variant a does not reproduce ratio_link")
        T = stairs_prep(C) if stem == SC.STEM else None
        meta[stem] = dict(set=sets[stem], rho=C["rho"], n_linkable_units=int(len(C["ids"])), n_regions=C["nreg"],
                          m_pairs=sum(x["type"] == "m" for x in C["pairs"]), dR_pairs=sum(x["type"] == "d_R" for x in C["pairs"]),
                          lightness_m=sum(x["type"] == "m" and x["cls"] == "lightness" for x in C["pairs"]), workdir_unchanged=C["listing_ok"])
        per[stem] = {}
        for st in ST:
            rg, info, aux = run_setting(C, st)
            rec = dict(links_used=int(info.get("links_used", 0)), **pair_counts(C, rg))
            if T is not None:
                rec["stairs"] = stairs_view(C, T, rg, aux)
            per[stem][st["key"]] = rec
        print(f"{stem}: rho {C['rho']:.3f}, units {len(C['ids'])}, m {meta[stem]['m_pairs']} (lightness {meta[stem]['lightness_m']}), "
              f"dR {meta[stem]['dR_pairs']}; control a_d0.5_average: false m {per[stem]['a_d0.5_average']['m_false']}, "
              f"dR joined {per[stem]['a_d0.5_average']['dR_joined']}", flush=True)
    pooled = {}
    stems19 = [s for s in val if s != EXCL]
    for st in ST:
        k = st["key"]
        agg = {f: sum(per[s][k][f] for s in stems19) for f in ("links_used", "m_total", "m_apart_regions", "m_same_region", "m_false",
                                                                "m_false_lightness", "b_apart_regions", "b_false", "dR_total",
                                                                "dR_apart_regions", "dR_same_region", "dR_joined")}
        agg["images_with_false_links"] = sum(per[s][k]["m_false"] > 0 for s in stems19)
        pooled[k] = dict(setting=st, **agg)
    (OUT / "results.json").write_text(json.dumps(dict(images=val, pooled_over=stems19, excluded=EXCL, meta=meta, pooled=pooled, per_image=per),
                                                 indent=1, default=float))
    with open(OUT / "per_image.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["setting", "image", "links_used", "m_total", "m_apart_regions", "m_false", "m_false_lightness", "b_false", "dR_total",
                    "dR_apart_regions", "dR_same_region", "dR_joined", "m_false_pairs"])
        for st in ST:
            for s in val:
                r = per[s][st["key"]]
                w.writerow([st["key"], s, r["links_used"], r["m_total"], r["m_apart_regions"], r["m_false"], r["m_false_lightness"], r["b_false"],
                            r["dR_total"], r["dR_apart_regions"], r["dR_same_region"], r["dR_joined"],
                            " ".join(f"{x['t']}({x['cls']})" for x in r["m_false_ids"])])
    print("pooled (19 images):")
    for k, v in pooled.items():
        a = per[SC.STEM][k]["stairs"]
        e = per[EXCL][k]
        print(f"{k:22s} false m {v['m_false']:3d} (lightness {v['m_false_lightness']:2d}; {v['images_with_false_links']} img) b {v['b_false']:2d} | "
              f"dR joined {v['dR_joined']:3d}/{v['dR_apart_regions']} apart (+{v['dR_same_region']} same region) | 084: m {e['m_false']} dR {e['dR_joined']} | "
              f"023 largest {a['largest_tread_group']} groups {a['n_tread_groups']} apart {a.get('apart')} {a['first_failing']}", flush=True)


if __name__ == "__main__":
    main()
