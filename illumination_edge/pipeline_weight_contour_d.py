#!/usr/bin/env python3
"""Pipeline study: two smoothness-weight arms on top of arm d that passed the contour-on-d round 2 pair-level screen
(METRICS.md "Contour on d, round 2"; in-sample on the 60 train images; nothing adopted). For the evaluation session to
export R, register, and build bundles with pipeline_bundles.py. log_chromaticity env, label-free:

    illumination_edge/run.sh pipeline_weight_contour_d.py export   --arm d_ceil_a470 [--stems S ...] [--out DIR] [--workers 4]
    illumination_edge/run.sh pipeline_weight_contour_d.py register --arm d_ceil_a470      # writes the manifest; pin its SHA-256
    illumination_edge/run.sh pipeline_weight_contour_d.py verify   --arm d_cont_L20 --out DIR   # train only: vs round 2

Arms (R = the relaxation map before shaping; weight = configuration 3's shaping, as every arm):
  d_ceil_a470  (g) R = R_d, except on images with alpha_map <= 4.70 deg: R = 0 where R_b - R_f > 1e-6
                   (R_b, R_d, R_f = the registered R of b_disc_cand, d_soft_conf, f_cand_ceiling)
  d_cont_L20   (h) nodes = k = 7 edge centres (ceiling contour dense/) with 1 - w_d >= 0.5; links contour_vote
                   (omega 40, g 0) U (omega 20, g 11); Z = nodes of components with < 20 centres; R = 0 at pixels within
                   5 px of Z and strictly nearer Z than the other nodes, and at pixels with 1 - w_d >= 0.5 and no node
                   within 5 px; R_d elsewhere. Distances are exact (integer offsets), so R is bit-reproducible.
  d_lvl_g      level control of g: w = w_d^p (p 0.7708) on images with alpha_map <= 4.70 deg, w_d elsewhere
  d_lvl_h      level control of h: w = w_d^p (p 0.6841) on every image
  d_ratio_lo08 local contour ratio test: crossings of d-relaxed curves with material boundaries (round 1) whose
               3-channel log-step difference delta > 0.8 un-relax the curve's nodes within 15 px of the crossing
               (5 px attribution, exact distances)
  c_ceil       c + ceiling contour: R = R_c, 0 where R_b - R_f > 1e-6 (every image)
  c_lvl        level control of c_ceil: w = w_c^p (p 0.6522) on every image
  c_floor_q1_m01 / _m02  illumination floor on c: k = 7 centres with c relaxation >= 0.5 whose flank step
               |med b[6, 12] - med b[-12, -6]| > depth_1 + 0.1 (0.2) are un-relaxed (5 px exact attribution);
               depth_1 = P99(opening(a n̄)) - P1(closing(a n̄)) from arm c's first solve (needs runs/c_disc_conf.g_none.r_frozen)
  c_ceil2      c + ceiling with the groove fix: grooves (dark band, W <= 4, flanks differ >= 0.1) get setting C's step rule
               on their flanks, re-voted (L 10, v 0.3); R_c = 0 where k(d(illum_cand)) > k(d(illum2)) (exact distances)
  c_fuse_q02 / q05 / q10  cue fusion (round 9): gradient-boosted trees on 13 label-free cues at c-relaxed k = 7 centres;
               un-relax where P(material) >= the threshold losing 2 / 5 / 10% of relaxed train shadow pairs (out of fold);
               train images use their fold's model, all other images the all-60 refit (edge_pipeline/configs/
               pipeline_study/weights/c_fuse/, SHA-256 pinned)
Without --out, export writes to edge_pipeline/outputs/pipeline_study/weights/<arm>/ and refuses if that folder lies in
another worktree (a symlinked read-only input).
"""

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import common as C

EP = C.CODEBASE / "edge_pipeline"
for p in (EP, EP / "tools", C.CODEBASE / "edges"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import contour_vote as CV  # noqa: E402
import pipeline_bundles as PB  # noqa: E402
from edge_pipeline import weight_export as WE  # noqa: E402

ARMS = ("d_ceil_a470", "d_cont_L20", "d_lvl_g", "d_lvl_h", "d_ratio_lo08", "c_ceil", "c_lvl", "c_floor_q1_m01", "c_floor_q1_m02", "c_ceil2",
        "c_fuse_q02", "c_fuse_q05", "c_fuse_q10")
CONTOUR_VOTE_SHA = "4332438123fed279b4a9110d832ff7191284cf72fa5a74ecab3fc7fc476019fd"   # ceiling-contour b95ffba, unchanged


def cfg_path(arm):
    return PB.CFG_DIR / "weights" / f"{arm}.json"


def arm_R_checked(arm, stem):
    """A registered input arm's R file, checked against its pinned manifest."""
    cfg = json.loads(cfg_path(arm).read_text())
    man = C.CODEBASE / cfg["reference"]["manifest"]
    if WE.sha(man) != cfg["reference"]["manifest_sha256"]:
        raise SystemExit(f"{arm}: manifest is not the pinned one")
    f = man.parent / f"{stem}.npz"
    if json.loads(man.read_text())["images"][stem]["file_sha256"] != WE.sha(f):
        raise SystemExit(f"{f}: not the registered R file")
    return np.load(f)["R"]


def R_ceil_alpha(stem, p):
    """Base arm (d unless params.base_arm) with R = 0 where R_b - R_f > eps; on images with alpha_map <= the gate, or on
    every image when alpha_gate_deg is None."""
    Rd = arm_R_checked(p.get("base_arm", "d_soft_conf"), stem)
    a = None
    if p.get("alpha_gate_deg") is not None:
        a = json.loads((C.CODEBASE / p["alpha_source"]).read_text())[stem]["alpha_map"]
        if not a <= p["alpha_gate_deg"]:
            return Rd, dict(alpha_map=a, gated=False, removed_px=0)
    Rb, Rf = arm_R_checked("b_disc_cand", stem), arm_R_checked("f_cand_ceiling", stem)
    M = (Rb.astype(np.float64) - Rf.astype(np.float64)) > p["eps"]
    return np.where(M, np.float32(0), Rd).astype(Rd.dtype), dict(alpha_map=a, gated=True, removed_px=int(M.sum()))


def _min_d2(sel_mask, rad):
    """Exact squared distance to the nearest True pixel within rad (integer offsets); inf beyond."""
    H, W = sel_mask.shape
    out = np.full((H, W), np.inf)
    r2 = rad * rad
    k = int(np.floor(rad))
    pad = np.zeros((H + 2 * k, W + 2 * k), bool)
    pad[k:k + H, k:k + W] = sel_mask
    for dy in range(-k, k + 1):
        for dx in range(-k, k + 1):
            d2 = dy * dy + dx * dx
            if d2 > r2 + 1e-9:
                continue
            hit = pad[k + dy:k + dy + H, k + dx:k + dx + W]
            np.minimum(out, np.where(hit, float(d2), np.inf), out=out)
    return out


def R_cont(stem, p):
    if WE.sha(C.CODEBASE / "edges" / "contour_vote.py") != CONTOUR_VOTE_SHA:
        raise SystemExit("edges/contour_vote.py differs from ceiling-contour b95ffba")
    Rd = arm_R_checked("d_soft_conf", stem)
    relax_d = 1.0 - WE.shape(Rd)[0].astype(np.float64)
    dense_dir = (C.CODEBASE / p["nodes"]["dense_dir"]).resolve()
    man = {}
    for line in (dense_dir.parent / "dense_sha256.txt").read_text().splitlines():
        h, _, name = line.partition("  ")
        man[Path(name.strip()).name] = h
    if WE.sha(dense_dir.parent / "dense_sha256.txt") != p["nodes"]["dense_manifest_sha256"]:
        raise SystemExit("dense_sha256.txt is not the pinned one")
    f = dense_dir / f"{stem}.npz"
    if man.get(f.name) != WE.sha(f):
        raise SystemExit(f"{f}: differs from dense_sha256.txt")
    D = np.load(f)
    if tuple(int(v) for v in D["shape"]) != Rd.shape:
        raise SystemExit(f"{stem}: dense shape differs from R")
    rows, cols, ang = D["rows"].astype(np.int64), D["cols"].astype(np.int64), D["ang"].astype(np.float64)
    sel = relax_d[rows, cols] >= p["nodes"]["rho"]
    r, c, t = rows[sel], cols[sel], ang[sel]
    E = np.concatenate([CV.link_edges(r, c, t, Rd.shape, lk["omega_deg"], lk["g"]) for lk in p["links"]])
    lab = CV.components(len(r), E)
    clen = np.bincount(lab)[lab] if len(lab) else np.zeros(0, np.int64)
    z = clen < p["L"]
    Zm, Km = np.zeros(Rd.shape, bool), np.zeros(Rd.shape, bool)
    Zm[r[z], c[z]] = True
    Km[r[~z], c[~z]] = True
    rad = p["attribution_px"]
    dz2, dk2 = _min_d2(Zm, rad), _min_d2(Km, rad)
    zero = (dz2 <= rad * rad + 1e-9) & (dz2 < dk2)
    stray = (relax_d >= p["nodes"]["rho"]) & ~np.isfinite(np.minimum(dz2, dk2))
    out = Rd.copy()
    out[zero | stray] = 0
    return out, dict(nodes=int(len(r)), short_nodes=int(z.sum()), zero_px=int(zero.sum()), stray_px=int(stray.sum()))


def R_level(stem, p):
    """Level control: w = w_base^p on the arm's images (R = (1 - w^p) / 0.95), R_base elsewhere (base d unless
    params.base_arm)."""
    Rd = arm_R_checked(p.get("base_arm", "d_soft_conf"), stem)
    if p.get("alpha_gate_deg") is not None:
        a = json.loads((C.CODEBASE / p["alpha_source"]).read_text())[stem]["alpha_map"]
        if not a <= p["alpha_gate_deg"]:
            return Rd, dict(alpha_map=a, applied=False)
    w = WE.shape(Rd)[0].astype(np.float64)
    return ((1.0 - w ** p["p"]) / 0.95).astype(np.float32), dict(applied=True)


def R_ratio_local(stem, p):
    """Local contour ratio test: crossings with delta > t un-relax their curve's nodes within local_px of q."""
    import contour_on_d as X
    if WE.sha(C.CODEBASE / "edges" / "contour_vote.py") != CONTOUR_VOTE_SHA:
        raise SystemExit("edges/contour_vote.py differs from ceiling-contour b95ffba")
    Rd = arm_R_checked("d_soft_conf", stem)
    relax_d = 1.0 - WE.shape(Rd)[0].astype(np.float64)
    G = X.geometry(stem, relax_d, X.manifests(), exact=True)
    delta = X.log_steps(stem, G)
    r, c = G["r"], G["c"]
    z = np.zeros(len(r), bool)
    for si, v in delta.items():
        if v > p["t"]:
            s = G["sites"][si]
            z |= (G["curve"] == s["curve"]) & (np.hypot(r - s["q"][0], c - s["q"][1]) <= p["local_px"] + 1e-9)
    Zm, Km = np.zeros(Rd.shape, bool), np.zeros(Rd.shape, bool)
    Zm[r[z], c[z]] = True
    Km[r[~z], c[~z]] = True
    rad = p["attribution_px"]
    dz2, dk2 = _min_d2(Zm, rad), _min_d2(Km, rad)
    out = Rd.copy()
    out[(dz2 <= rad * rad + 1e-9) & (dz2 < dk2)] = 0
    return out, dict(crossings=len(delta), firing=int(sum(v > p["t"] for v in delta.values())), z_nodes=int(z.sum()))


def R_fuse(stem, p):
    """c_fuse: the round 9 classifier's map (fold model for train images, all-60 refit otherwise); model files pinned."""
    import contour_on_d as X
    import fuse_run as FR
    for name, h in p["model_files_sha256"].items():
        if WE.sha(FR.MODEL_DIR / f"{name}.json") != h:
            raise SystemExit(f"c_fuse model file {name}.json differs from the pinned SHA-256")
    Rc = arm_R_checked("c_disc_conf", stem)
    return FR.node_map(stem, Rc, X.manifests(), q=p["q"])


def _solve_check(stem, p):
    """Arm c's first solve (the depth source): its content hash must equal the c bundle's for the image."""
    import floor_run as F
    j = json.loads((F.RUN / stem / f"{stem}_optimum.json").read_text())
    b = json.loads((F.CBUN / f"{stem}.json").read_text())
    if j["content_hash"] != b["content_hash"] or j.get("cap") != p["solve_cap"]:
        raise SystemExit(f"{stem}: arm c's solve does not match its bundle / cap")
    return WE.sha(F.RUN / stem / f"{stem}_optimum.npz")


def R_floor(stem, p):
    import contour_on_d as X
    import floor_run as F
    Rc = arm_R_checked("c_disc_conf", stem)
    sol = _solve_check(stem, p)
    R, info = F.floor_map(stem, Rc, p["q"], p["margin"], X.manifests())
    return R, dict(info, solve_npz_sha256=sol)


def R_ceil2(stem, p):
    import contour_on_d as X
    import floor_run as F
    if WE.sha(C.CODEBASE / "edges" / "contour_vote.py") != CONTOUR_VOTE_SHA:
        raise SystemExit("edges/contour_vote.py differs from ceiling-contour b95ffba")
    Rc = arm_R_checked("c_disc_conf", stem)
    return F.ceil2_map(stem, Rc, X.manifests())


FN = {"d_ceil_a470": R_ceil_alpha, "d_cont_L20": R_cont, "d_lvl_g": R_level, "d_lvl_h": R_level,
      "d_ratio_lo08": R_ratio_local, "c_ceil": R_ceil_alpha, "c_lvl": R_level,
      "c_floor_q1_m01": lambda s, p: R_floor(s, p), "c_floor_q1_m02": lambda s, p: R_floor(s, p), "c_ceil2": lambda s, p: R_ceil2(s, p),
      "c_fuse_q02": lambda s, p: R_fuse(s, p), "c_fuse_q05": lambda s, p: R_fuse(s, p), "c_fuse_q10": lambda s, p: R_fuse(s, p)}


def one(job):
    arm, stem, out = job
    cv2.setNumThreads(1)
    cfg = WE.load_weight_config(cfg_path(arm), require_pinned=False)
    R, info = FN[arm](stem, cfg["params"])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{stem}.npz", R=R)
    (out / f"{stem}.json").write_text(json.dumps(dict(stem=stem, weight_config=WE.record(cfg), entry=WE.entry(R), info=info,
                                                      code=dict(pipeline_weight_contour_d=WE.sha(Path(__file__)))), indent=1))
    return stem, info


def out_dir(arm, out):
    if out:
        return Path(out)
    d = PB.OUTW / arm
    if not str(d.resolve()).startswith(str(C.CODEBASE.resolve())):
        raise SystemExit(f"{d} resolves into another worktree ({d.resolve()}); pass --out")
    return d


def export(arm, stems, out, workers):
    stems = stems or PB.all80()
    d = out_dir(arm, out)
    with ProcessPoolExecutor(min(workers, 4), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(one, [(arm, s, str(d)) for s in stems]))
    print(json.dumps(dict(arm=arm, out=str(d), images=len(res)), indent=1))


def register(arm, out):
    cfg = WE.load_weight_config(cfg_path(arm), require_pinned=False)
    d = out_dir(arm, out)
    ent = {}
    for s in PB.all80():
        R = np.load(d / f"{s}.npz")["R"]
        rec = json.loads((d / f"{s}.json").read_text())
        if WE.entry(R) != rec["entry"] or rec["weight_config"]["param_hash"] != cfg["param_hash"]:
            raise SystemExit(f"{s}: file differs from its export record")
        ent[s] = dict(WE.entry(R), file_sha256=WE.sha(d / f"{s}.npz"))
    print(arm, "manifest SHA-256 to pin:", WE.write_manifest(cfg, ent, d / "manifest.json"))


def verify(arm, out):
    """Train only: the exported R equals round 2's map (contour_on_d), and pair values equal round 2's rows."""
    import contour_on_d as X
    import m_confusion as MC
    import material_trace as MT
    import subprocess
    import sobel_base_run as SBR
    d = Path(out)
    st = PB.split_table()
    train = sorted(s for s, r in st.items() if r["split"] == "train")
    man = X.manifests()
    rows2 = {(q["image"], q["id"]): q for q in json.loads((X.OUT2 / "rows.json").read_text())}
    rows3 = {(q["image"], q["id"]): q for q in json.loads((X.OUT3 / "rows.json").read_text())}
    res3 = json.loads((X.OUT3 / "results.json").read_text())
    al = X.alpha_map()
    res = {}
    for s in train:
        R = np.load(d / f"{s}.npz")["R"]
        Rd = np.load(X.PB.OUTW / "d_soft_conf" / f"{s}.npz")["R"]
        rowsK = rows2
        if arm.startswith("c_fuse_"):
            rows9 = {(q["image"], q["id"]): q for q in json.loads((X.OUT / "round9" / "rows.json").read_text())}
            key = arm.split("_")[-1]
            ref = R
            rowsK = {k_: dict(v={key: q["v"][key]}, d=q["d"]) for k_, q in rows9.items()}
        elif arm in ("c_floor_q1_m01", "c_floor_q1_m02", "c_ceil2"):
            rows5 = {(q["image"], q["id"]): q for q in json.loads((X.OUT / "round5" / "rows.json").read_text())}
            key = {"c_floor_q1_m01": "q1_m0.1", "c_floor_q1_m02": "q1_m0.2", "c_ceil2": "ceil2"}[arm]
            ref = R                                     # map identity is by construction; the check is on pair values
            rowsK = {k_: dict(v={key: q["v"][key]}, d=q["d"]) for k_, q in rows5.items()}
        elif arm in ("c_ceil", "c_lvl"):
            res4 = json.loads((X.OUT4 / "cceil.json").read_text())
            rows4 = {(q["image"], q["id"]): q for q in json.loads((X.OUT4 / "cceil_rows.json").read_text())}
            Rc = np.load(X.PB.OUTW / "c_disc_conf" / f"{s}.npz")["R"]
            if arm == "c_ceil":
                Rb = np.load(X.PB.OUTW / "b_disc_cand" / f"{s}.npz")["R"]
                Rf = np.load(X.PB.OUTW / "f_cand_ceiling" / f"{s}.npz")["R"]
                ref = np.where((Rb.astype(np.float64) - Rf.astype(np.float64)) > 1e-6, np.float32(0), Rc)
                key = "cf"
            else:
                ref = X.control_R(Rc, res4["p"]["p"])
                key = "ctl"
            rowsK = {k_: dict(v={key: q[key]}, d=q["d"]) for k_, q in rows4.items()}
        elif arm in ("d_lvl_g", "d_lvl_h"):
            P = res3["p_g" if arm == "d_lvl_g" else "p_h"]["p"]
            on = arm == "d_lvl_h" or al[s] <= 4.70
            ref = X.control_R(Rd, P) if on else Rd
            key = ("ctl_g" if arm == "d_lvl_g" else "ctl_h") if on else None
            rowsK = rows3
        elif arm == "d_ratio_lo08":
            relax_d = 1.0 - WE.shape(Rd)[0].astype(np.float64)
            G = X.geometry(s, relax_d, man)
            delta = X.log_steps(s, G)
            z = np.zeros(len(G["r"]), bool)
            for si, v in delta.items():
                if v > 0.8:
                    q_ = G["sites"][si]["q"]
                    z |= (G["curve"] == G["sites"][si]["curve"]) & (np.hypot(G["r"] - q_[0], G["c"] - q_[1]) <= 15.0 + 1e-9)
            ref = X.unrelax(Rd, G["r"], G["c"], z)
            key = "Lo0.8"
            rowsK = rows3
        elif arm == "d_ceil_a470":
            Rb = np.load(X.PB.OUTW / "b_disc_cand" / f"{s}.npz")["R"]
            Rf = np.load(X.PB.OUTW / "f_cand_ceiling" / f"{s}.npz")["R"]
            ref = np.where((Rb.astype(np.float64) - Rf.astype(np.float64)) > 1e-6, np.float32(0), Rd) if al[s] <= 4.70 else Rd
            key = "df" if al[s] <= 4.70 else None
        else:
            relax_d = 1.0 - WE.shape(Rd)[0].astype(np.float64)
            G = X.geometry(s, relax_d, man)
            Nm = np.zeros(Rd.shape, bool)
            Nm[G["r"], G["c"]] = True
            stray = (relax_d >= X.RHO) & (C.dist_to(Nm) > X.ATTR_D)
            ref = X.unrelax(Rd, G["r"], G["c"], G["comp_len"] < 20, stray)
            key = "L20"
        relax = 1.0 - WE.shape(R)[0].astype(np.float64)
        txt = subprocess.run(["git", "show", f"{SBR.TAG}:metrics/annotations/{s}.json"], cwd=SBR.ROOT, check=True,
                             capture_output=True, text=True).stdout
        ones = np.ones(R.shape, bool)
        dmax = 0.0
        for p in json.loads(txt)["pairs"]:
            if p["type"] not in X.TYPES:
                continue
            b = MC.seg_hits(MT.qd(p), ones)
            q = rowsK[(s, p["id"])]
            want = q["v"][key] if key else q["d"]
            dmax = max(dmax, abs(float(relax[b[:, 0], b[:, 1]].max()) - want))
        res[s] = dict(R_equal=bool(np.array_equal(R, ref)), max_abs_dR=float(np.max(np.abs(R.astype(np.float64) - ref))),
                      pair_max_abs=dmax)
    summ = dict(arm=arm, images=len(res), R_equal_all=all(v["R_equal"] for v in res.values()),
                max_abs_dR=max(v["max_abs_dR"] for v in res.values()), pair_max_abs=max(v["pair_max_abs"] for v in res.values()))
    summ["passed"] = bool(summ["max_abs_dR"] <= WE.R_TOL and summ["pair_max_abs"] <= 1e-6)
    (d / "verify.json").write_text(json.dumps(dict(summary=summ, images=res), indent=1))
    print(json.dumps(summ, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("export", "register", "verify"))
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--stems", nargs="*")
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "export":
        export(a.arm, a.stems, a.out, a.workers)
    elif a.cmd == "register":
        register(a.arm, a.out)
    else:
        verify(a.arm, a.out)


if __name__ == "__main__":
    main()
