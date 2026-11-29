#!/usr/bin/env python3
"""Phase 8g (parallel; CPU only; train + val only). Definitions: METRICS.md "Phase 8g (parallel)". Outputs under
outputs/phase8g/.

    edge_pipeline/run_cpu.sh tools/phase8g.py bundles0 [--workers 20]   # Part 0: illum_only_b_v1 bundles, gate, READY
    edge_pipeline/run_cpu.sh tools/phase8g.py report0  [--workers 24]   # Part 0: shares (labelled)
    edge_pipeline/run_cpu.sh tools/phase8g.py cleanup  [--dry-run]       # Part H
    edge_pipeline/run_cpu.sh tools/phase8g.py collect  [--workers 24]   # per-image records for Parts 1-4
    edge_pipeline/run_cpu.sh tools/phase8g.py part1 | part2 | part3 | part4
"""

import argparse
import shutil
import subprocess
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase8b_regions import labels, pool, sets_of  # noqa: E402
from edge_pipeline import harness as HA  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402
from edge_pipeline.hashing import file_sha256  # noqa: E402

OUT = SRC.OUT / "phase8g"
V1B = SRC.OUT / "bundles"
BASE = "illum_only_regions_v1"
B0 = "illum_only_b_v1"
CFG_DIR = SRC.ROOT / "configs" / "phase8g"
CS = SRC.OUT / "phase8f" / "cscores"
CREATED = "2026-11-28T00:00:00"


# ---------------------------------------------------------------- Part 0
def make_config0():
    from edge_pipeline import config as CF
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    src = (SRC.ROOT / "configs" / f"{BASE}.yaml").read_text().splitlines()
    k = 0
    while k < len(src) and src[k].startswith("#"):
        k += 1
    sha = file_sha256(CS / "thresholds.json")
    out = [f"# {B0}: {BASE} plus coinciding (b) edges (Phase 8g Part 0, parallel): suppressed step nodes on shadow-like",
           "# contours (score < 0.5) are exempt from the subtraction and relax; their material evidence and regions v1 are unchanged. Not adopted."]
    for ln in src[k:]:
        if ln.strip().startswith("name:") and not ln.startswith(" "):
            ln = f"name: {B0}"
        if ln.startswith("# reserved slots"):
            out += ["  - name: coinciding_b          # Phase 8g Part 0: shadow-like contours among suppressed step nodes",
                    "    enabled: true", "    params:", "      p_max: 0.5", "      r_sub: 2.0", f"      cache_sha256: \"{sha}\"", ""]
        out.append(ln)
        if ln.strip().startswith("r_sub:") and ln.startswith("  r_sub"):
            out.append("  lift_subtraction: coinciding_b         # Phase 8g: nodes coinciding_b examined relax (subtraction lifted)")
    (CFG_DIR / f"{B0}.yaml").write_text("\n".join(out) + "\n")
    cfg = CF.load(CFG_DIR / f"{B0}.yaml")
    assert cfg.policy.lift_subtraction == "coinciding_b" and [e.name for e in cfg.pass1][-1] == "coinciding_b"
    return CF.config_hash(cfg)


def _b0_one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import bundle_reader as BR
    from edge_pipeline import config as CF
    from edge_pipeline import pipeline as PL
    from edge_pipeline import policy as PO
    from edge_pipeline import writer as WR
    from edge_pipeline.hashing import array_sha256
    from edge_pipeline.provenance import LOCK
    setname, stem, out_dir = job
    cfg = CF.load(CFG_DIR / f"{B0}.yaml")
    run = PL.run(cfg, setname, stem)
    b = WR.bundle_from_run(run, cfg, created=CREATED)
    g = run.graph
    sup0 = PO.suppressed(g, cfg.policy.r_sub)
    lift = PO.lifted(g, "coinciding_b")
    info = dict(stem=stem, set=setname, content_hash=b.content_hash(), w_sha256=array_sha256(b.w), region_hash=b.region["meta"]["content_hash"],
                n_suppressed=int(sup0.sum()), n_b=int((sup0 & lift).sum()), n_lift_outside_sup=int((lift & ~sup0).sum()))
    if out_dir is None:                                   # determinism pass: recompute only
        return info
    b.write(out_dir)
    lock = file_sha256(LOCK)
    r = BR.read_bundle(out_dir, stem, expect_env_hash=lock)
    with np.load(Path(out_dir) / f"{stem}.npz") as z:
        na = {k: z[k] for k in z.files}
    with np.load(V1B / BASE / f"{stem}.npz") as z:
        oa = {k: z[k] for k in z.files}
    same = lambda keys: all(k in na and na[k].dtype == oa[k].dtype and na[k].shape == oa[k].shape and na[k].tobytes() == oa[k].tobytes() for k in keys)
    keys = sorted(k for k in oa if k.startswith("region/")) + ["group_ids", "isd", "w_geom_term", "graph/p_mat", "graph/p_illum"]
    info |= dict(reader_ok=r["content_hash"] == b.content_hash(), env_hash_is_lock=b.provenance["env"]["env_hash"] == lock,
                 groups_in_reader=bool(np.array_equal(r["region"]["s2"], r["group_ids"])), base_arrays_identical=bool(same(keys)),
                 w_le_base=bool((na["w"] <= oa["w"]).all()), w_changed=bool(not np.array_equal(na["w"], oa["w"])))
    return info


def cmd_bundles0(a):
    ch = make_config0()
    d = OUT / "bundles" / B0
    if (d / "READY").exists():
        raise SystemExit(f"{d}/READY exists: refusing to overwrite a released bundle set")
    jobs = SRC.jobs_42() + SRC.jobs_38()
    r1 = pool(_b0_one, [(s, t, str(d)) for s, t in jobs], a.workers)
    r2 = {r["stem"]: r for r in pool(_b0_one, [(s, t, None) for s, t in jobs], a.workers)}
    keys = ("reader_ok", "env_hash_is_lock", "groups_in_reader", "base_arrays_identical", "w_le_base")
    for r in r1:
        r["recomputed_equal"] = all(r[k] == r2[r["stem"]][k] for k in ("content_hash", "w_sha256", "region_hash"))
    S = dict(n=len(r1), config=B0, config_hash=ch, cache_thresholds_sha256=file_sha256(CS / "thresholds.json"),
             **{k: int(sum(r[k] for r in r1)) for k in keys + ("recomputed_equal", "w_changed")},
             no_lift_outside_suppressed=int(sum(r["n_lift_outside_sup"] == 0 for r in r1)),
             sha256_sorted_content_hashes=hashlib.sha256("\n".join(sorted(f"{r['stem']}:{r['content_hash']}" for r in r1)).encode()).hexdigest())
    S["pass"] = all(S[k] == len(jobs) for k in keys + ("recomputed_equal", "no_lift_outside_suppressed"))
    for k, R in sets_of(r1).items():
        S[f"share_b_{k}"] = dict(n_suppressed=int(sum(r["n_suppressed"] for r in R)), n_b=int(sum(r["n_b"] for r in R)))
        S[f"share_b_{k}"]["share"] = S[f"share_b_{k}"]["n_b"] / max(S[f"share_b_{k}"]["n_suppressed"], 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "bundles0.json").write_text(json.dumps(dict(summary=S, run1=r1), indent=1))
    if S["pass"]:
        (d / "READY").write_bytes(b"")
    print(json.dumps(S, indent=1))


def _r0_one(job):
    import cv2
    cv2.setNumThreads(1)
    import phase6_ab as P6
    from edge_pipeline import bundle as BU
    from edge_pipeline import labels as LB
    setname, stem, pairs = job
    ang = LB.angle_classes(setname, stem, pairs)
    cls = {p["t"]: ang[p["t"]][1] for p in pairs if p["type"] == "m"}
    b0 = BU.read(V1B / BASE, stem)
    b1 = BU.read(OUT / "bundles" / B0, stem)
    a0, a1 = HA.illum_node_set(b0), HA.illum_node_set(b1)
    out = dict(set=setname, stem=stem, n_nodes_base=int(a0.sum()), n_nodes_b=int(a1.sum()), arms={})
    for nm, b in (("base", b0), ("b", b1)):
        out["arms"][nm] = dict(merged=P6.decorate(HA.combined_cells(b.w, pairs), cls),
                               contour=P6.decorate(HA.combined_cells(b.w, pairs, long_rule=HA.contour_long_on(b.w < 0.5, a0)), cls))
    return out


def forms0():
    import phase6_ab as P6
    f = P6.forms()
    f |= {"b_relaxed_pf": (("b",), "wrel"), "b_relaxed_cont": (("b",), "relax"), "i_recall_pf": (("i",), "wrel"), "i_recall_cont": (("i",), "relax")}
    return f


def cmd_report0(a):
    T = labels()
    res = pool(_r0_one, [(s, st, T[(s, st)]) for s, st in SRC.jobs_42() + SRC.jobs_38()], a.workers)
    forms = forms0()
    S = dict(per_set={})
    for k, R in sets_of(res).items():
        idx = HA.boot_index(len(R))
        E = dict(nodes=dict(base=int(sum(r["n_nodes_base"] for r in R)), b=int(sum(r["n_nodes_b"] for r in R))))
        for rule in ("merged", "contour"):
            Pb = HA.per_image([r["arms"]["base"][rule] for r in R], forms)
            Pn = HA.per_image([r["arms"]["b"][rule] for r in R], forms)
            E[rule] = dict(base=HA.rate_table(Pb, idx), b=HA.rate_table(Pn, idx), delta=HA.delta_table(Pn, Pb, idx))
        S["per_set"][k] = E
    txt = json.dumps(S, indent=1, default=float)
    (OUT / "report0.json").write_text(txt)
    rows = (("b_relaxed_pf", "b pairs relaxed (pass/fail)"), ("b_relaxed_cont", "b pairs relaxed (continuous)"),
            ("conf_long_pf", "confusion on m (pass/fail)"), ("conf_long_cont", "confusion on m (continuous)"),
            ("conf_long_pf_within_lightness", "confusion on lightness-like m (pass/fail)"), ("conf_long_pf_within_chromatic", "confusion on chromatic m (pass/fail)"),
            ("i_recall_pf", "shadow recall (pass/fail)"), ("i_recall_cont", "shadow recall (continuous)"), ("recall_pf", "recall i + b (pass/fail)"))
    L = ["# Phase 8g Part 0: coinciding (b) edges relax (illum_only_b_v1 vs illum_only_regions_v1)", "", f"report0.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`.", ""]
    for k, E in S["per_set"].items():
        L += [f"## The {k}", "", f"Relaxing node pixels: base {E['nodes']['base']}, with b {E['nodes']['b']}.", ""]
        for rule in ("merged", "contour"):
            L += [f"### {rule} rule", "", "| quantity | base (w / unw) | with b (w / unw) | Δ weighted [CI] | Δ unweighted [CI] |", "|---|---|---|---|---|"]
            for key, lab in rows:
                b0, b1, d = E[rule]["base"][key], E[rule]["b"][key], E[rule]["delta"][key]
                L.append(f"| {lab} | {b0['w']['value']:.3f} / {b0['u']['value']:.3f} | {b1['w']['value']:.3f} / {b1['u']['value']:.3f} | "
                         f"{d['w']['value']:+.4f} [{d['w']['ci95'][0]:+.4f}, {d['w']['ci95'][1]:+.4f}] | {d['u']['value']:+.4f} [{d['u']['ci95'][0]:+.4f}, {d['u']['ci95'][1]:+.4f}] |")
            L.append("")
    (OUT / "report0.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------- Part H
P8 = SRC.OUT
DELETE = ([P8 / "phase8d_rev" / "bundles", P8 / "phase8d_rev" / "s1_tg0.05", P8 / "phase8d_rev" / "s1_tg0.1", P8 / "phase8b" / "s1",
           P8 / "phase8e" / "bundles" / "A", P8 / "phase8a" / "bundles"]
          + [P8 / "phase8b" / "bundles" / f"{arm}_regions_v3_b{b}" for arm in ("illum_only", "working_default", "working_default_nolap")
             for b in ("0.5", "1", "2", "8")])
MANIFESTS = {"phase8d_rev/bundles": (P8 / "phase8d_rev" / "bundles.json", "b354d8b6"), "phase8e/bundles/A": (P8 / "phase8e" / "bundles_A.json", "2585b1ca"),
             "phase8a/bundles": (P8 / "phase8a" / "bundles.json", "5a84978d"), "phase8b/bundles": (P8 / "phase8b" / "bundles.json", "1152a282"),
             "phase8b/s1": (P8 / "phase8b" / "s1a4.json", "6adc35bb")}
KEEP = [P8 / "phase8b" / "bundles" / f"{arm}_regions_v3_b4" for arm in ("illum_only", "working_default", "working_default_nolap")] + \
       [P8 / "phase8e" / "bundles" / "C", P8 / "phase8f" / "bundles", OUT / "bundles" / B0, P8 / "phase8d_rev" / "rho"]


def tree_manifest(d):
    lines = sorted(f"{p.relative_to(d)}:{file_sha256(p)}" for p in Path(d).rglob("*") if p.is_file())
    return hashlib.sha256("\n".join(lines).encode()).hexdigest(), len(lines)


def du(path):
    return int(subprocess.run(["du", "-sb", str(path)], capture_output=True, text=True, check=True).stdout.split()[0])


def cmd_cleanup(a):
    dec = (SRC.CODEBASE / "illumination_edge" / "DECISIONS.md").read_text()
    for d in DELETE + KEEP:
        if d.is_symlink() or any(par.is_symlink() for par in d.parents if SRC.ROOT in par.parents or par == SRC.ROOT):
            raise SystemExit(f"{d}: under a symlink (main checkout): refused")
    for name, (mf, pre) in MANIFESTS.items():
        sha = file_sha256(mf)
        if not sha.startswith(pre) or sha not in dec:
            raise SystemExit(f"{name}: manifest {mf.name} SHA-256 {sha[:8]} not recorded in DECISIONS.md")
    missing = [str(d) for d in DELETE if not d.exists()]
    rec = dict(delete=[], keep={}, missing=missing)
    tot = 0
    for d in DELETE:
        if not d.exists():
            continue
        n = du(d)
        tot += n
        e = dict(path=str(d.relative_to(SRC.ROOT)), bytes=n)
        if "s1" in d.name:
            e["tree_sha256"], e["n_files"] = tree_manifest(d)
        rec["delete"].append(e)
    for d in KEEP:
        if not d.exists():
            raise SystemExit(f"{d}: a set to keep is missing")
        rec["keep"][str(d.relative_to(SRC.ROOT))] = du(d)
    rec["bytes_to_free"] = tot
    rec["outputs_bytes_before"] = sum(du(P8 / x) for x in ("phase8a", "phase8b", "phase8d_rev", "phase8e", "phase8f", "phase8g"))
    if a.dry_run:
        print(json.dumps(rec, indent=1))
        return
    for d in DELETE:
        if d.exists():
            shutil.rmtree(d)
    rec["outputs_bytes_after"] = sum(du(P8 / x) for x in ("phase8a", "phase8b", "phase8d_rev", "phase8e", "phase8f", "phase8g"))
    rec["freed_bytes"] = rec["outputs_bytes_before"] - rec["outputs_bytes_after"]
    (OUT / "cleanup.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: v for k, v in rec.items() if k != "delete"} | dict(n_deleted=len(rec["delete"])), indent=1))


# ---------------------------------------------------------------- Parts 1-4: per-image records
REC = OUT / "records"
SH_NAMES = ("1", "x", "y", "z", "xy", "yz", "xz", "x2-y2", "3z2-1")


def sh9(n):
    x, y, z = n[..., 0], n[..., 1], n[..., 2]
    return np.stack([np.ones_like(x), x, y, z, x * y, y * z, x * z, x * x - y * y, 3 * z * z - 1], -1)


def huber_fit(X, y, iters=20):
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    for _ in range(iters):
        r = y - X @ beta
        s = 1.4826 * np.median(np.abs(r - np.median(r)))
        if s < 1e-9:
            break
        w = np.minimum(1.0, 1.345 * s / np.maximum(np.abs(r), 1e-12))
        sw = np.sqrt(w)
        beta = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
    return beta


def _collect_one(job):
    import cv2
    cv2.setNumThreads(1)
    SRC.ie_path()
    import annotate_pairs as AP
    import common as C
    from edge_pipeline import adapters as AD
    from edge_pipeline import bundle as BU
    from edge_pipeline import cues as CU
    from edge_pipeline import labels as LB
    from edge_pipeline import regions_v4 as R4
    from edge_pipeline import shadow_score as SS
    from edge_pipeline import split_trace as ST
    from edge_pipeline import sun as SU
    from edge_pipeline.policy import dist_to
    setname, stem, pairs = job
    ev, _, _ = AD.load(setname, stem)
    paths = AD.image_inputs(setname, stem)
    img = C.load_rgb(paths["image"])
    p, valid = C.log_rgb(img), C.valid_mask(img)
    H, W = valid.shape
    b = BU.read(V1B / BASE, stem)
    isd = b.isd.astype(np.float64)
    s2 = b.region["arrays"]["s2"]
    g = b.graph
    matd = dist_to(g.raster(g.labels["p_mat"] >= 0.5, False, bool))
    cells = HA.combined_cells(b.w, pairs)
    ang = LB.angle_classes(setname, stem, pairs)
    rho = R4.load_rho(stem)
    rinfo = json.loads((R4.RHO_DIR / f"{stem}.json").read_text())
    n_med = np.array(rinfo["n_med"], float)
    n_med /= np.linalg.norm(n_med)
    ctx = SS.Context(ev, rho)
    gz = np.load(paths["geom"])
    nh, nv, sky = gz["n_hat"].astype(np.float64), gz["normal_valid"].astype(bool), gz["sky_mask"].astype(bool)
    h, w = nv.shape
    dem = ev.get("geom.depth_edge_mask").astype(bool)
    occ = dem[(np.arange(H) * h // H)][:, (np.arange(W) * w // W)]
    occd = dist_to(occ) if occ.any() else np.full((H, W), np.inf)
    f_, cx, cy, isrc = SU.intrinsics(paths["geom"], (h, w))
    bad = np.zeros(valid.shape, bool)
    net = lambda r, c: (int(r) * h // H, int(c) * w // W)
    # Part 3: shading fit per region (network resolution)
    small = cv2.resize(img.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    valid_s = np.all((small > 0) & (small < 65000), -1)
    ys = np.log(np.maximum(small.astype(np.float64), 1.0)) @ n_med
    s2n = s2[(np.arange(h) * H // h)][:, (np.arange(w) * W // w)]
    area = np.bincount(s2.ravel())
    amin = 0.0005 * s2.size
    nn = nh / np.maximum(np.linalg.norm(nh, axis=-1, keepdims=True), 1e-12)
    ok = nv & ~sky & valid_s
    fits = {}
    lab_ok = s2n[ok]
    yv, Xv = ys[ok], sh9(nn[ok])
    order = np.argsort(lab_ok, kind="stable")
    bnd = np.searchsorted(lab_ok[order], np.arange(len(area) + 1))
    for r in np.flatnonzero(area >= amin):
        if r == 0:
            continue
        sel = order[bnd[r]:bnd[r + 1]]
        if len(sel) < 30:
            continue
        beta = huber_fit(Xv[sel], yv[sel])
        res = yv[sel] - Xv[sel] @ beta
        sst = float(((yv[sel] - yv[sel].mean()) ** 2).sum())
        fits[int(r)] = dict(beta=beta.tolist(), r2=float(1 - (res ** 2).sum() / sst) if sst > 0 else float("nan"), n=int(len(sel)), area=int(area[r]))
    # Part 2: contour-level features of every contour (Phase 8f, v1 features)
    Pq = rho["pts"]
    pl = {}
    for r0, c0, s, cid, dr, dc in zip(Pq["pr"], Pq["pc"], Pq["depth"], Pq["contour"], Pq["dark_r"], Pq["dark_c"]):
        if not s < 0:
            continue
        br_, bc_ = int(np.clip(2 * r0 - dr, 0, H - 1)), int(np.clip(2 * c0 - dc, 0, W - 1))
        md, nd = AP.patch_stats(p, valid, bad, int(dr), int(dc), CU.Q_HALF)[0], AP.patch_stats(isd, valid, bad, int(dr), int(dc), CU.Q_HALF)[0]
        nb_ = AP.patch_stats(isd, valid, bad, br_, bc_, CU.Q_HALF)[0]
        if not all(np.all(np.isfinite(x)) for x in (md, nd, nb_)):
            continue
        nb = nd / np.linalg.norm(nd) + nb_ / np.linalg.norm(nb_)
        pl.setdefault(int(cid), []).append((md, nb / np.linalg.norm(nb), float(s)))
    cf = SS.contour_features(ctx, None, pl)
    with np.load(CS / f"{stem}.npz") as z:
        logit = dict(zip(z["ids"].tolist(), z["logit"].tolist()))
    # Part 4: additive-vs-multiplicative per contour (cached)
    am_cache = {}

    def addmult(cid):
        if cid in am_cache:
            return am_cache[cid]
        sel = np.flatnonzero(Pq["contour"] == cid)
        grp = {}
        for j in sel:
            dr, dc = int(Pq["dark_r"][j]), int(Pq["dark_c"][j])
            br_, bc_ = int(np.clip(2 * Pq["pr"][j] - dr, 0, H - 1)), int(np.clip(2 * Pq["pc"][j] - dc, 0, W - 1))
            D = AP.patch_stats(p, valid, bad, dr, dc, CU.Q_HALF)[0]
            B = AP.patch_stats(p, valid, bad, br_, bc_, CU.Q_HALF)[0]
            if np.all(np.isfinite(D)) and np.all(np.isfinite(B)):
                grp.setdefault(int(s2[dr, dc]), []).append((D, B))
        big = sorted((k for k, v in grp.items() if len(v) >= 2), key=lambda k: (-len(grp[k]), k))[:2]
        if len(big) < 2:
            am_cache[cid] = float("nan")
            return am_cache[cid]
        L, Lam = [], []
        for k in big:
            D = np.median([x[0] for x in grp[k]], 0)
            B = np.median([x[1] for x in grp[k]], 0)
            L.append(float(np.mean(B - D)))
            Lam.append(float(np.mean(np.exp(B) - np.exp(D))))
        a1 = abs(L[0] - L[1]) / max(abs(L[0]) + abs(L[1]), 1e-12)
        a2 = abs(Lam[0] - Lam[1]) / max(abs(Lam[0]) + abs(Lam[1]), 1e-12)
        am_cache[cid] = float(a1 - a2)
        return am_cache[cid]

    G3 = np.ones(3) / np.sqrt(3)
    angd = lambda u, v: float(np.degrees(np.arccos(np.clip(u @ v / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-12), -1, 1))))
    out = []
    for pr in pairs:
        q = pr["q"]
        ar, ac, br, bc = (int(round(float(q[k]))) for k in ("a_row", "a_col", "b_row", "b_col"))
        ha, hb = int(q["half_a"]), int(q["half_b"])
        c = cells[pr["t"]]
        rec = dict(t=pr["t"], type=pr["type"], w4=float(pr["w4"]), cls=ang[pr["t"]][1], wrel=bool(c["wrel"]), relax=float(c["relax"]),
                   wrel_long=bool(c["wrel_long"]), relax_long=float(c["relax_long"]))
        _, sr, sc, _, _ = ST.segment(q, (H, W))
        cr = occd[sr, sc] <= 2.0
        rec["occl"] = bool(cr.any())
        rec["occl_covered"] = bool((matd[sr[cr], sc[cr]] <= 2.0).any()) if cr.any() else False
        L_ = float(np.hypot(br - ar, bc - ac))
        u = np.array([br - ar, bc - ac]) / max(L_, 1e-9)
        er, ec = ar + pr["edge_pos"] * u[0], ac + pr["edge_pos"] * u[1]
        rr, cc = CU.disc_pixels(ctx.raw, er, ec, 3.0)
        rec["nostep"] = bool(len(rr) == 0)
        cl = ctx.lab[rr, cc] if len(rr) else np.zeros(0, int)
        cl = cl[cl > 0]
        cid = int(np.bincount(cl).argmax()) if len(cl) else 0
        rec["cid"], rec["clogit"] = cid, (logit.get(cid) if cid else None)
        ma, mb = AP.patch_stats(p, valid, bad, ar, ac, ha)[0], AP.patch_stats(p, valid, bad, br, bc, hb)[0]
        na, nb = AP.patch_stats(isd, valid, bad, ar, ac, ha)[0], AP.patch_stats(isd, valid, bad, br, bc, hb)[0]
        if all(np.all(np.isfinite(x)) for x in (ma, mb, na, nb)):
            a_dark = ma.mean() <= mb.mean()
            dark, bright = (ma, mb) if a_dark else (mb, ma)
            (drc, brc) = (((ar, ac), (br, bc)) if a_dark else ((br, bc), (ar, ac)))
            nbar = na / np.linalg.norm(na) + nb / np.linalg.norm(nb)
            nbar /= np.linalg.norm(nbar)
            Dl = bright - dark
            rec["neutral"] = angd(Dl, G3) - angd(Dl, nbar)
            rec["bright_anchor"] = float(bright @ n_med) - float(rho["anchor"])
            rn, cn = net(*brc)
            if nv[rn, cn]:
                ray = np.array([(cn - cx) / f_, (rn - cy) / f_, 1.0])
                rec["grazing"] = float(np.degrees(np.arccos(np.clip(abs(nn[rn, cn] @ ray) / np.linalg.norm(ray), 0, 1))))
            rec["obs_dark"] = float((dark - bright) @ n_med)
            ra, rb = int(s2[drc]), int(s2[brc])
            rec["same_region"] = bool(ra == rb)
            dn, bn = net(*drc), net(*brc)
            if ra == rb and ra in fits and nv[dn] and nv[bn]:
                beta = np.array(fits[ra]["beta"])
                rec["pred_dark"] = float(sh9(nn[dn]) @ beta - sh9(nn[bn]) @ beta)
        rec["addmult"] = addmult(cid) if cid else float("nan")
        out.append(rec)
    R = dict(set=setname, stem=stem, split=SRC.split_of(stem), glossy=bool(SRC.split_table()[stem].get("glossy_pool")), intrinsics=isrc,
             pairs=out, fits=fits, contours=dict(ids=sorted(cf), feats=[cf[i] for i in sorted(cf)], logit=[logit.get(i) for i in sorted(cf)]))
    REC.mkdir(parents=True, exist_ok=True)
    (REC / f"{stem}.json").write_text(json.dumps(R, default=float))
    return dict(stem=stem, n_pairs=len(out), n_fits=len(fits), n_contours=len(cf))


def cmd_collect(a):
    T = labels()
    res = pool(_collect_one, [(s, st, T[(s, st)]) for s, st in SRC.jobs_42() + SRC.jobs_38()], a.workers)
    print(json.dumps(dict(n=len(res), pairs=sum(r["n_pairs"] for r in res), fits=sum(r["n_fits"] for r in res), contours=sum(r["n_contours"] for r in res))))


def records():
    R = [json.loads((REC / f"{st}.json").read_text()) for _, st in SRC.jobs_42() + SRC.jobs_38()]
    return R


def share(R, den, num, weighted=True):
    """Ratio of per-image sums over the pairs selected by den, with a 95% image-bootstrap CI."""
    A = np.array([[sum((r["w4"] if weighted else 1.0) * bool(num(r)) for r in x["pairs"] if den(r)),
                   sum((r["w4"] if weighted else 1.0) for r in x["pairs"] if den(r))] for x in R], float)
    idx = HA.boot_index(len(R))
    return dict(value=HA._ratio(A), ci95=HA.ci(HA._ratio(A, idx)), num=float(A[:, 0].sum()), den=float(A[:, 1].sum()))


def fmt(d, nd=3):
    return f"{d['value']:.{nd}f} [{d['ci95'][0]:.{nd}f}, {d['ci95'][1]:.{nd}f}]"


def save(name, S, L):
    txt = json.dumps(S, indent=1, default=float)
    (OUT / f"{name}.json").write_text(txt)
    L.insert(1, "")
    L.insert(2, f"{name}.json SHA-256 `{hashlib.sha256(txt.encode()).hexdigest()}`.")
    (OUT / f"{name}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


TYPES = (("m lightness", lambda r: r["type"] == "m" and r["cls"] == "lightness"), ("m chromatic", lambda r: r["type"] == "m" and r["cls"] == "chromatic"),
         ("m (class undefined)", lambda r: r["type"] == "m" and r["cls"] not in ("lightness", "chromatic")),
         ("b", lambda r: r["type"] == "b"), ("i", lambda r: r["type"] == "i"), ("others", lambda r: r["type"] not in ("m", "b", "i")))


def cmd_part1(a):
    R = records()
    S, L = dict(per_set={}), ["# Phase 8g Part 1: occlusion test", "", "Crossing = the pair's segment passes within 2 px of DA3's occlusion mask."]
    ok = []
    for k, RR in sets_of(R).items():
        X = [r for x in RR for r in x["pairs"] if r["occl"]]
        E = dict(n_cross=len(X), w_cross=float(sum(r["w4"] for r in X)),
                 types={nm: dict(n=sum(1 for r in X if f(r)), w=float(sum(r["w4"] for r in X if f(r)))) for nm, f in TYPES})
        mb = lambda r: r["type"] in ("m", "b")
        E["mb_share_w"] = share(RR, lambda r: r["occl"], mb)
        E["mb_share_u"] = share(RR, lambda r: r["occl"], mb, False)
        E["covered_all_w"] = share(RR, lambda r: r["occl"], lambda r: r["occl_covered"])
        E["covered_mb_w"] = share(RR, lambda r: r["occl"] and mb(r), lambda r: r["occl_covered"])
        E["covered_mb_u"] = share(RR, lambda r: r["occl"] and mb(r), lambda r: r["occl_covered"], False)
        E["i_crossing_w"] = share(RR, lambda r: r["type"] == "i", lambda r: r["occl"])
        E["i_crossing_u"] = share(RR, lambda r: r["type"] == "i", lambda r: r["occl"], False)
        E["m_crossing_w"] = share(RR, lambda r: r["type"] == "m", lambda r: r["occl"])
        E["rule"] = dict(mb_ge_90=bool(E["mb_share_w"]["value"] >= 0.90), uncovered_ge_10=bool(1 - E["covered_mb_w"]["value"] >= 0.10))
        ok.append(E["rule"]["mb_ge_90"] and E["rule"]["uncovered_ge_10"])
        S["per_set"][k] = E
        L += ["", f"## The {k}", "", f"Crossing pairs: {E['n_cross']} (weight {E['w_cross']:.1f}).", "", "| type | count | weight | weight share |", "|---|---|---|---|"]
        for nm, _ in TYPES:
            t = E["types"][nm]
            L.append(f"| {nm} | {t['n']} | {t['w']:.1f} | {t['w'] / max(E['w_cross'], 1e-12):.3f} |")
        L += ["", f"- m + b share of crossing pairs: weighted {fmt(E['mb_share_w'])}, unweighted {fmt(E['mb_share_u'])}.",
              f"- Crossings covered by detected material evidence: all pairs {fmt(E['covered_all_w'])}; m + b {fmt(E['covered_mb_w'])} (unweighted {fmt(E['covered_mb_u'])}).",
              f"- Shadow pairs that cross an occlusion edge: weighted {fmt(E['i_crossing_w'])}, unweighted {fmt(E['i_crossing_u'])} (material pairs: {fmt(E['m_crossing_w'])}).",
              f"- Rule: m + b ≥ 90% of crossing weight: {E['rule']['mb_ge_90']}; ≥ 10% of the m + b crossing weight uncovered: {E['rule']['uncovered_ge_10']}."]
    S["pass"] = bool(all(ok))
    L += ["", f"**Registered rule (both sets): {'PASS' if S['pass'] else 'FAIL'}.** Nothing is adopted."]
    save("part1", S, L)


def cmd_part2(a):
    from edge_pipeline import shadow_score as SS
    R = records()
    tr = [x for x in R if x["split"] == "train"]
    allc = lambda xs: [f for x in xs for f in x["contours"]["feats"]]
    feat = {x["stem"]: dict(zip(x["contours"]["ids"], x["contours"]["feats"])) for x in R}
    pe = lambda xs, sel: [(x["stem"], r) for x in xs for r in x["pairs"] if r["cid"] and sel(r) and r["clogit"] is not None]
    P1 = pe(tr, lambda r: True)
    V = SS.raw_matrix([feat[s][r["cid"]] for s, r in P1] + allc(tr))
    y = np.r_[np.ones(len(P1)), np.zeros(len(V) - len(P1))]
    m = SS.fit("lr", V, y)
    wfun = lambda items: np.exp(-SS.score(m, SS.raw_matrix([feat[s][r["cid"]] for s, r in items]))) if items else np.zeros(0)
    Itr = pe(tr, lambda r: r["type"] == "i")
    w_tr = wfun(Itr)
    clip = float(np.quantile(w_tr, 0.99))
    w_tr = np.minimum(w_tr, clip)
    s_tr = np.array([r["clogit"] for _, r in Itr])
    o = np.argsort(s_tr)
    cw = np.cumsum(w_tr[o]) / w_tr.sum()
    FPRS = (0.01, 0.05, 0.1)
    thr = {f"{f:g}": float(s_tr[o][np.searchsorted(cw, 1 - f)]) for f in FPRS}
    thr_u = {f"{f:g}": float(np.quantile(s_tr, 1 - f)) for f in FPRS}
    n_i_tr = sum(1 for x in tr for r in x["pairs"] if r["type"] == "i")
    e8 = json.loads((SRC.OUT / "phase8e" / "score" / "model_gbt.json").read_text())["thresholds"]
    S = dict(classifier=dict(n_pair_edges=len(P1), n_edges=int(len(V) - len(P1)), auc=float(__import__("edge_pipeline.cues", fromlist=["x"]).auc(SS.score(m, V)[y == 1], SS.score(m, V)[y == 0]))),
             shadow_pairs_train=dict(n_with_edge=len(Itr), n_total=n_i_tr, ess=float(w_tr.sum() ** 2 / (w_tr ** 2).sum()), clip=clip),
             thresholds_weighted=thr, thresholds_unweighted=thr_u, thresholds_pair_level_8e=e8, per_set={})
    for k, RR in sets_of(R).items():
        L_ = np.array([v for x in RR for v in x["contours"]["logit"] if v is not None])
        S["per_set"][k] = dict(n_edges=int(len(L_)), flagged_weighted={f: float((L_ >= t).mean()) for f, t in thr.items()},
                               flagged_unweighted={f: float((L_ >= t).mean()) for f, t in thr_u.items()}, flagged_8e={f: float((L_ >= t).mean()) for f, t in e8.items()})
    va = [x for x in R if x["split"] == "val"]
    Iva = pe(va, lambda r: r["type"] == "i")
    w_va = np.minimum(wfun(Iva), clip)
    s_va = np.array([r["clogit"] for _, r in Iva])
    S["val"] = dict(n=len(Iva), fpr_weighted={f: float((w_va * (s_va >= t)).sum() / w_va.sum()) for f, t in thr.items()},
                    fpr_unweighted={f: float((s_va >= t).mean()) for f, t in thr.items()})
    L = ["# Phase 8g Part 2: edge-level thresholds for the score", "",
         f"Classifier (pair edges vs all edges, train): {len(P1)} pair edges, {S['classifier']['n_edges']} edges, AUC {S['classifier']['auc']:.3f}.",
         f"Train shadow pairs with an edge: {len(Itr)} of {n_i_tr}; effective sample size of the weights {S['shadow_pairs_train']['ess']:.1f} (clip {clip:.2f}).", "",
         "| shadow-edge FPR | threshold, edge-weighted | unweighted (edge scores) | 8e pair-level | val weighted FPR at the threshold |", "|---|---|---|---|---|"]
    for f in FPRS:
        kf = f"{f:g}"
        L.append(f"| {f:.0%} | {thr[kf]:.3f} | {thr_u[kf]:.3f} | {e8[kf]:.3f} | {S['val']['fpr_weighted'][kf]:.3f} |")
    L += ["", "Share of all edges flagged (score ≥ threshold):", "", "| set | edges | edge-weighted 1 / 5 / 10% | unweighted | 8e pair-level |", "|---|---|---|---|---|"]
    for k, E in S["per_set"].items():
        L.append(f"| {k} | {E['n_edges']} | " + " / ".join(f"{E['flagged_weighted'][f'{f:g}']:.3f}" for f in FPRS) + " | "
                 + " / ".join(f"{E['flagged_unweighted'][f'{f:g}']:.3f}" for f in FPRS) + " | " + " / ".join(f"{E['flagged_8e'][f'{f:g}']:.3f}" for f in FPRS) + " |")
    save("part2", S, L)


def corr_ci(R, sel):
    from scipy.stats import pearsonr, spearmanr
    per = [[(r["pred_dark"], r["obs_dark"]) for r in x["pairs"] if sel(r) and "pred_dark" in r] for x in R]
    allp = np.array([v for p in per for v in p])
    if len(allp) < 5:
        return dict(n=int(len(allp)))
    out = dict(n=int(len(allp)), pearson=float(pearsonr(allp[:, 0], allp[:, 1])[0]), spearman=float(spearmanr(allp[:, 0], allp[:, 1])[0]))
    bp, bs = [], []
    for row in HA.boot_index(len(R)):
        X = np.array([v for i in row for v in per[i]])
        if len(X) >= 5 and X[:, 0].std() > 0 and X[:, 1].std() > 0:
            bp.append(pearsonr(X[:, 0], X[:, 1])[0])
            bs.append(spearmanr(X[:, 0], X[:, 1])[0])
    out |= dict(pearson_ci95=HA.ci(bp), spearman_ci95=HA.ci(bs))
    return out


def cmd_part3(a):
    R = records()
    S, L = dict(per_set={}), ["# Phase 8g Part 3: diffuse edges", "", "No step response = no step.raw pixel within 3 px of the edge point. Relaxation: illum_only_regions_v1, combined metric."]
    for k, RR in sets_of(R).items():
        E = {}
        for t, nm in (("i", "shadow"), ("m", "material")):
            E[nm] = dict(nostep_w=share(RR, lambda r, t=t: r["type"] == t, lambda r: r["nostep"]),
                         nostep_u=share(RR, lambda r, t=t: r["type"] == t, lambda r: r["nostep"], False),
                         relaxed_nostep_w=share(RR, lambda r, t=t: r["type"] == t and r["nostep"], lambda r: r["wrel"]),
                         relaxed_step_w=share(RR, lambda r, t=t: r["type"] == t and not r["nostep"], lambda r: r["wrel"]),
                         relax_cont_nostep=float(np.mean([r["relax"] for x in RR for r in x["pairs"] if r["type"] == t and r["nostep"]] or [np.nan])))
        r2 = np.array([f["r2"] for x in RR for f in x["fits"].values()])
        ar = np.array([f["area"] for x in RR for f in x["fits"].values()])
        o = np.argsort(r2)
        cw = np.cumsum(ar[o]) / ar.sum()
        E["fit"] = dict(n_regions=int(len(r2)), q=[float(v) for v in np.quantile(r2, [0.1, 0.25, 0.5, 0.75, 0.9])], area_weighted_median=float(r2[o][np.searchsorted(cw, 0.5)]))
        sel = lambda r: r["type"] == "i" and r["nostep"] and r.get("same_region")
        E["nostep_i_same_region"] = dict(n=sum(1 for x in RR for r in x["pairs"] if sel(r)), corr=corr_ci(RR, sel))
        E["all_i_same_region_corr"] = corr_ci(RR, lambda r: r["type"] == "i" and r.get("same_region"))
        S["per_set"][k] = E
        L += ["", f"## The {k}", "", "| pairs | no step (weighted) | no step (count share) | relaxed, no step (weighted) | relaxed, with step (weighted) |", "|---|---|---|---|---|"]
        for nm in ("shadow", "material"):
            e = E[nm]
            L.append(f"| {nm} | {fmt(e['nostep_w'])} | {e['nostep_u']['value']:.3f} | {fmt(e['relaxed_nostep_w'])} | {fmt(e['relaxed_step_w'])} |")
        f = E["fit"]
        c = E["nostep_i_same_region"]["corr"]
        c2 = E["all_i_same_region_corr"]
        L += ["", f"Shading fit: {f['n_regions']} regions; R² quantiles 10/25/50/75/90% = " + ", ".join(f"{v:.3f}" for v in f["q"]) + f"; area-weighted median {f['area_weighted_median']:.3f}.",
              f"No-step shadow pairs inside one region: {E['nostep_i_same_region']['n']}, with a prediction {c.get('n', 0)}; "
              + (f"Pearson {c['pearson']:.3f} [{c['pearson_ci95'][0]:.3f}, {c['pearson_ci95'][1]:.3f}], Spearman {c['spearman']:.3f} [{c['spearman_ci95'][0]:.3f}, {c['spearman_ci95'][1]:.3f}]."
                 if "pearson_ci95" in c else "too few for a correlation."),
              f"(For reference, all shadow pairs inside one region: n {c2.get('n', 0)}"
              + (f", Pearson {c2['pearson']:.3f} [{c2['pearson_ci95'][0]:.3f}, {c2['pearson_ci95'][1]:.3f}], Spearman {c2['spearman']:.3f}.)" if "pearson_ci95" in c2 else ".)")]
    save("part3", S, L)


def metal_glass_marks(stems):
    marks = {}
    for f in (SRC.IE / "glossy_dev" / "strata" / "bare_metal.json", SRC.IE / "glossy_dev" / "strata" / "glass_side.json",
              SRC.IE / "glossy_confirm" / "strata" / "bare_metal.json", SRC.IE / "glossy_confirm" / "strata" / "glass_side.json"):
        d = json.loads(f.read_text())
        for p in d.get("pairs", []):
            if isinstance(p, dict) and "image" in p:
                marks[(p["image"], str(p["t"]))] = f"strata:{d['stratum']}"
    key = json.loads((SRC.IE_OUT / "precision_char" / "key.json").read_text())["key"]
    rev = json.loads((SRC.IE_OUT / "precision_char" / "review" / "exports" / "precision_review_dev_2026-11-24T19-05-40.json").read_text())["rec"]
    for rid, v in rev.items():
        if v.get("metal_glass") == "yes" and rid in key:
            marks.setdefault((key[rid]["image"], str(key[rid]["t"])), "review:metal_glass")
    return {k: v for k, v in marks.items() if k[0] in stems}


def cmd_part4(a):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import phase8e as P8E
    R = records()
    marks = metal_glass_marks({x["stem"] for x in R})
    for x in R:
        for r in x["pairs"]:
            r["mg"] = (x["stem"], str(r["t"])) in marks
    conf = lambda r: r["type"] == "m" and r["wrel_long"]
    miss = lambda r: r["type"] == "i" and not r["wrel"]
    S, L = dict(per_set={}, n_marks=len(marks), n_marked_pairs=int(sum(r["mg"] for x in R for r in x["pairs"]))), \
        ["# Phase 8g Part 4: reflections (descriptive; no resolver)", "", f"Metal/glass marks matched to pairs: {sum(r['mg'] for x in R for r in x['pairs'])} (of {len(marks)} marks)."]
    CUES = ("neutral", "bright_anchor", "grazing", "addmult")
    for k, RR in sets_of(R).items():
        tot = lambda f: float(sum(r["w4"] for x in RR for r in x["pairs"] if f(r)))
        totx = lambda xs, f: float(sum(r["w4"] for x in xs for r in x["pairs"] if f(r)))
        G = [x for x in RR if x["glossy"]]
        E = dict(n_glossy=len(G), n_images=len(RR))
        E["glossy"] = dict(conf_share=totx(G, conf) / max(tot(conf), 1e-12), m_weight_share=totx(G, lambda r: r["type"] == "m") / max(tot(lambda r: r["type"] == "m"), 1e-12),
                           miss_share=totx(G, miss) / max(tot(miss), 1e-12), i_weight_share=totx(G, lambda r: r["type"] == "i") / max(tot(lambda r: r["type"] == "i"), 1e-12),
                           conf_rate_glossy=share(G, lambda r: r["type"] == "m", lambda r: r["wrel_long"]) if G else None,
                           conf_rate_nonglossy=share([x for x in RR if not x["glossy"]], lambda r: r["type"] == "m", lambda r: r["wrel_long"]),
                           miss_rate_glossy=share(G, lambda r: r["type"] == "i", lambda r: not r["wrel"]) if G else None,
                           miss_rate_nonglossy=share([x for x in RR if not x["glossy"]], lambda r: r["type"] == "i", lambda r: not r["wrel"]))
        E["metal_glass"] = dict(conf_share=tot(lambda r: conf(r) and r["mg"]) / max(tot(conf), 1e-12), m_weight_share=tot(lambda r: r["type"] == "m" and r["mg"]) / max(tot(lambda r: r["type"] == "m"), 1e-12),
                                miss_share=tot(lambda r: miss(r) and r["mg"]) / max(tot(miss), 1e-12), i_weight_share=tot(lambda r: r["type"] == "i" and r["mg"]) / max(tot(lambda r: r["type"] == "i"), 1e-12),
                                n_m=sum(1 for x in RR for r in x["pairs"] if r["type"] == "m" and r["mg"]), n_i=sum(1 for x in RR for r in x["pairs"] if r["type"] == "i" and r["mg"]))
        E["auc"] = {}
        if G:
            for cue in CUES:
                pos = [(i, r[cue]) for i, x in enumerate(G) for r in x["pairs"] if r["type"] == "m" and r["mg"] and np.isfinite(r.get(cue, np.nan))]
                neg = [(i, r[cue]) for i, x in enumerate(G) for r in x["pairs"] if r["type"] == "m" and not r["mg"] and np.isfinite(r.get(cue, np.nan))]
                n_pos = sum(1 for x in G for r in x["pairs"] if r["type"] == "m" and r["mg"])
                n_neg = sum(1 for x in G for r in x["pairs"] if r["type"] == "m" and not r["mg"])
                E["auc"][cue] = dict(P8E._auc_ci(pos, neg, len(G)), coverage_pos=len(pos) / max(n_pos, 1), coverage_neg=len(neg) / max(n_neg, 1))
        S["per_set"][k] = E
        g, mg = E["glossy"], E["metal_glass"]
        L += ["", f"## The {k}", "", f"Glossy images: {E['n_glossy']} of {E['n_images']}.", "",
              "| group | share of confusion weight | its share of m weight | share of missed-shadow weight | its share of i weight |", "|---|---|---|---|---|",
              f"| glossy images | {g['conf_share']:.3f} | {g['m_weight_share']:.3f} | {g['miss_share']:.3f} | {g['i_weight_share']:.3f} |",
              f"| metal/glass pairs ({mg['n_m']} m, {mg['n_i']} i) | {mg['conf_share']:.3f} | {mg['m_weight_share']:.3f} | {mg['miss_share']:.3f} | {mg['i_weight_share']:.3f} |", ""]
        if G:
            L.append(f"Confusion rate on m: glossy {fmt(g['conf_rate_glossy'])}, non-glossy {fmt(g['conf_rate_nonglossy'])}; missed-shadow rate: glossy {fmt(g['miss_rate_glossy'])}, non-glossy {fmt(g['miss_rate_nonglossy'])}.")
            L += ["", "Metal/glass m pairs vs other m pairs within the glossy images (AUC > 0.5: metal/glass higher):", "", "| cue | AUC [95% CI] | n metal/glass, other | coverage |", "|---|---|---|---|"]
            for cue in CUES:
                e = E["auc"][cue]
                L.append(f"| {cue} | {e['value']:.3f} [{e['ci95'][0]:.3f}, {e['ci95'][1]:.3f}] | {e['n_pos']}, {e['n_neg']} | {e['coverage_pos']:.2f}, {e['coverage_neg']:.2f} |")
    save("part4", S, L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("bundles0")
    p.add_argument("--workers", type=int, default=20)
    for n in ("report0", "collect"):
        p = sub.add_parser(n)
        p.add_argument("--workers", type=int, default=24)
    p = sub.add_parser("cleanup")
    p.add_argument("--dry-run", action="store_true")
    for n in ("part1", "part2", "part3", "part4"):
        sub.add_parser(n)
    a = ap.parse_args()
    dict(bundles0=cmd_bundles0, report0=cmd_report0, cleanup=cmd_cleanup, collect=cmd_collect, part1=cmd_part1, part2=cmd_part2,
         part3=cmd_part3, part4=cmd_part4)[a.cmd](a)


if __name__ == "__main__":
    main()
