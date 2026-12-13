#!/usr/bin/env python3
"""Pipeline study, Stage 0: the relaxation maps R of the five smoothness-weight arms, exported through the versioned
weight gate (edge_pipeline/edge_pipeline/weight_export.py), with the pair-level consistency gate (METRICS.md "Pipeline
study, Stage 0"). log_chromaticity env (the env every pair-level run of these arms used); label-free except the gate,
which reads only the stored pair values and the annotated segment geometry.

    illumination_edge/run.sh pipeline_weights.py export [--stems S ...] [--workers 8]   # R for a-e, gate a, pair gate
    illumination_edge/run.sh pipeline_weights.py register                               # write the b-e manifests
    illumination_edge/run.sh pipeline_weights.py verify --arm b_disc_cand [--stems S ...] # recompute, gate vs manifest

Arms (R = the relaxation map before shaping; weight = configuration 3's shaping of R, floor 0.05):
  a_cfg3        default (no configuration): policy.evaluate on the canonical configuration-3 bundle graph, R = its R_i
  b_disc_cand   R = policy.illum_relaxation_edt(F_cand, 2, 1), F_cand = thin_veto veto_w8_stageA illum
  c_disc_conf   R = kernel(dist_to(raw step), 2, 1) * (1 - c_spread), c on fine NMS ridges, capveto, D0 4, s 1, coarse, sd 3
  d_soft_conf   R = s_soft(w 0.10) * (1 - c_spread), capveto, D0 3, s 1, coarse, sd 3 (direct reading, no band)
  e_sobel_cont  R = m * cos^460(theta) * (1 - exp(-d^2 / 18)), k 9, gate sigma 0.10, d = dist_to(candidate m1)
Pair gate: per annotated i / m / b pair, the max over the pixels within 1 px of the A-B segment (m_confusion.seg_hits,
the pair runs' readout) of the arm's relaxation as its own pair run read it (1 - t_illum for a-d; min(R, 0.95) for e),
against the stored column: |difference| <= 1e-6 on every pair.
"""

import argparse
import json
import multiprocessing
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import common as C
import confidence_sub as CF
import continuous_screen as CSN
import m_confusion as MC
import material_trace as MT
import shadow_guards as SG
import sobel_base_run as SBR
import soft_step_conf as SSC

EP_ROOT = C.CODEBASE / "edge_pipeline"
if str(EP_ROOT) not in sys.path:
    sys.path.insert(0, str(EP_ROOT))
from edge_pipeline import policy as PO  # noqa: E402
from edge_pipeline import weight_export as WE  # noqa: E402

SB = SG.SB
OUTW = EP_ROOT / "outputs" / "pipeline_study" / "weights"
CFG_DIR = EP_ROOT / "configs" / "pipeline_study" / "weights"
ARMS = ("a_cfg3", "b_disc_cand", "c_disc_conf", "d_soft_conf", "e_sobel_cont")
REG = ARMS[1:]
TOL = 1e-6
# stored pair-level columns (folder, column id) and the readout each run applied to R
PAIR_REF = {"a_cfg3": ("continuous_screen", "discrete_frozen"), "b_disc_cand": ("continuous_screen", "discrete_cand"),
            "c_disc_conf": ("confidence_sub", "disc_capveto_D4_s1.0_coarse_sd3"),
            "d_soft_conf": ("soft_step_conf", "c_w0.1_capveto_D3_sd3"),
            "e_sobel_cont": ("continuous_screen", "k9_s0.1_cos460_cand_soft3")}


def configs():
    return {a: WE.load_weight_config(CFG_DIR / f"{a}.json", require_pinned=False) for a in REG}


def readout(arm, R):
    """The relaxation as the arm's own pair run read it (float64)."""
    if arm == "e_sobel_cont":
        return np.minimum(R.astype(np.float64), 0.95)
    return 1.0 - PO.transfer(R, WE.GAMMA, WE.W_MIN).astype(np.float64)


# ---------------------------------------------------------------- the arms' R
def R_b(stem, p):
    src = p["source"]
    f = C.CODEBASE / src["dir"] / f"{stem}.npz"
    listed = {}
    for line in (C.CODEBASE / src["manifest"]).read_text().splitlines():
        h, _, name = line.partition("  ")
        listed[name.strip()] = h
    if WE.sha(C.CODEBASE / src["manifest"]) != src["manifest_sha256"] or listed.get(f"./{Path(src['dir']).name}/{stem}.npz") != WE.sha(f):
        raise SystemExit(f"{f}: not the registered candidate mask")
    il = np.load(f)[src["key"]].astype(bool)
    return PO.illum_relaxation_edt(il.astype(np.float32), p["band"]["r0"], p["band"]["sigma"]), {"F_cand": WE.sha(f)}


def conf_map(Rr, conf):
    if conf["ridges"] != "fine_nms" or conf["coarse_D0"] != 2.0:
        raise SystemExit("confidence: only the registered fine-NMS ridges and coarse D0 2 are implemented (confidence_sub)")
    c = CF.cmap_of(Rr, dict(norm=conf["norm"], D0=float(conf["D0"]), s=float(conf["s"]), coarse=bool(conf["coarse"])))
    return CF.spread_full(c, int(conf["sd"]))


def R_c(raw, Rr, p):
    if p["band"] != {"kind": "fixed", "r0": 2.0, "sigma": 1.0}:
        raise SystemExit("c: the registered band is configuration 3's (r0 2, sigma 1)")
    k = CF.disc_kernel(C.dist_to(raw)).astype(np.float64)
    return (k * (1 - conf_map(Rr, p["confidence"]))).astype(np.float32)


def R_d(stem, Rr, p):
    ss = p["soft_step"]
    if ss["reading"] != "direct":
        raise SystemExit("d: the registered reading is direct")
    f = C.CODEBASE / ss["maps"] / f"{stem}.npz"
    s = SSC.reading(np.load(f)[ss["key"]], "c")
    return (s.astype(np.float64) * (1 - conf_map(Rr, p["confidence"]))).astype(np.float32), {"s_soft": WE.sha(f)}


def R_e(stem, p):
    sb, mat = p["sobel"], p["material"]
    if sb["alignment"] != "cos460" or mat["form"] != "soft":
        raise SystemExit("e: the registered alignment is cos460 with the soft material form")
    img = SB.load_rgb(SBR.img_path(stem))
    isdu = SB.load_isd(SBR.isd_path(stem), img.shape).astype(np.float64)
    isdu /= np.linalg.norm(isdu, axis=-1, keepdims=True)
    ch = SB.read_cache(SBR.CACHE, stem, int(sb["k"]))[0]
    fm = C.CODEBASE / mat["dir"] / f"{stem}.npz"
    d = C.dist_to(np.load(fm)[mat["key"]].astype(bool))
    H, W = d.shape
    v = ch["v"].reshape(-1, 3).astype(np.float64)
    vm = ch["vmag"].reshape(-1).astype(np.float64)
    n = isdu.reshape(-1, 3)
    vn = (v * n).sum(1)
    dp = np.linalg.norm(v - vn[:, None] * n, axis=1)
    th = np.arctan2(dp, np.abs(vn))
    m = vm ** 2 / (vm ** 2 + float(sb["gate_sigma"]) ** 2)
    R = m * np.cos(th) ** 460
    sd = float(mat["sd"])
    R = np.nan_to_num(R * (1 - np.exp(-d.reshape(-1).astype(np.float64) ** 2 / (2 * sd * sd))))
    # self-check: the continuous screen's own function gives min(R, 0.95) bit for bit
    ref = CSN.relax(ch["vmag"].reshape(-1), ch["v"].reshape(-1, 3), n, {"cand": d.reshape(-1)},
                    CSN.parse(f"k{sb['k']}_s{sb['gate_sigma']}_{sb['alignment']}_cand_soft{int(sd)}"), None)
    same = bool(np.array_equal(np.minimum(R, 0.95), ref))
    return R.reshape(H, W).astype(np.float32), {"cand_m1": WE.sha(fm), "relax_selfcheck": same}


# ---------------------------------------------------------------- one image
def pair_bands(stem, shape):
    txt = subprocess.run(["git", "show", f"{SBR.TAG}:metrics/annotations/{stem}.json"], cwd=SBR.ROOT, check=True,
                         capture_output=True, text=True).stdout
    pairs = [p for p in json.loads(txt)["pairs"] if p["type"] in ("i", "m", "b")]
    ones = np.ones(shape, bool)
    return pairs, [MC.seg_hits(MT.qd(p), ones) for p in pairs]


def one(stem):
    cv2.setNumThreads(1)
    t0 = time.time()
    cf = configs()
    R, info = {}, {}
    R["a_cfg3"], _, _, _, gate_a = WE.frozen_export(stem)
    info["a_cfg3"] = dict(gate=gate_a)
    R["b_disc_cand"], info["b_disc_cand"] = R_b(stem, cf["b_disc_cand"]["params"])
    D = SG.image_data(stem)
    Rr, rgates, raw = CF.ridge_inputs(stem, D)
    R["c_disc_conf"] = R_c(raw, Rr, cf["c_disc_conf"]["params"])
    info["c_disc_conf"] = dict(ridge_gates=rgates)
    R["d_soft_conf"], info["d_soft_conf"] = R_d(stem, Rr, cf["d_soft_conf"]["params"])
    info["d_soft_conf"]["ridge_gates"] = rgates
    R["e_sobel_cont"], info["e_sobel_cont"] = R_e(stem, cf["e_sobel_cont"]["params"])
    t_maps = time.time() - t0
    # pair gate
    pairs, bands = pair_bands(stem, raw.shape)
    pg = {}
    for arm in ARMS:
        x = readout(arm, R[arm])
        rows = []
        for p, b in zip(pairs, bands):
            v = x[b[:, 0], b[:, 1]]
            j = int(np.argmax(v))
            rows.append(dict(id=p["id"], type=p["type"], value=float(v[j]), at=[int(b[j, 0]), int(b[j, 1])]))
        pg[arm] = rows
    for arm in ARMS:
        d = OUTW / arm
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / f"{stem}.npz", R=R[arm])
        rec = dict(stem=stem, weight_config=(WE.record(WE.load_weight_config()) if arm == "a_cfg3" else WE.record(cf[arm])),
                   entry=WE.entry(R[arm]), info=info[arm], code=dict(pipeline_weights=WE.sha(Path(__file__)),
                                                                     weight_export=WE.sha(Path(WE.__file__))))
        (d / f"{stem}.json").write_text(json.dumps(rec, indent=1, default=str))
    return stem, pg, {a: info[a] for a in ARMS}, t_maps, time.time() - t0


def stored_columns():
    out = {}
    for arm, (fold, col) in PAIR_REF.items():
        Z = np.load(C.OUT / fold / "pair_values.npz")
        meta = json.loads((C.OUT / fold / "pair_meta.json").read_text())
        V = Z["V"][:, list(Z["ids"]).index(col)].astype(np.float64)
        out[arm] = {(m["image"], m["id"]): float(V[i]) for i, m in enumerate(meta)}
    return out


def export(stems, workers):
    stems = stems or [s for _, s in SBR.jobs()]
    t0 = time.time()
    with ProcessPoolExecutor(min(workers, 8), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(one, stems))
    wall = time.time() - t0
    ref = stored_columns()
    gate = {}
    for arm in ARMS:
        diffs, missing, worst = [], 0, None
        for stem, pg, _, _, _ in res:
            for r in pg[arm]:
                k = (stem, r["id"])
                if k not in ref[arm]:
                    missing += 1
                    continue
                dlt = abs(r["value"] - ref[arm][k])
                diffs.append(dlt)
                if worst is None or dlt > worst[0]:
                    worst = (dlt, stem, r["id"], r["type"], r["value"], ref[arm][k], r["at"])
        gate[arm] = dict(n_pairs=len(diffs), missing=missing, max_abs_diff=float(max(diffs)) if diffs else None,
                         n_over_tol=int(sum(d > TOL for d in diffs)), exact=int(sum(d == 0 for d in diffs)),
                         worst=dict(zip(("diff", "image", "id", "type", "value", "stored", "at"), worst)) if worst else None,
                         passed=bool(diffs and missing == 0 and max(diffs) <= TOL))
    a_gate = {s: inf["a_cfg3"]["gate"]["passed"] for s, _, inf, _, _ in res}
    e_self = {s: inf["e_sobel_cont"]["relax_selfcheck"] for s, _, inf, _, _ in res}
    rg = {s: inf["c_disc_conf"]["ridge_gates"] for s, _, inf, _, _ in res}
    summary = dict(images=len(res), wall_s=wall, workers=min(workers, 8), per_image_s={s: t for s, _, _, _, t in res},
                   pair_gate=gate, default_gate_all=all(a_gate.values()), default_gate_failed=[s for s, v in a_gate.items() if not v],
                   e_relax_selfcheck_all=all(e_self.values()),
                   ridge_replica_gates_all=all(g["frozen_m1"] and g["cap_m1"] for g in rg.values()))
    tag = "export" if len(res) == 80 else f"export_{len(res)}"
    (OUTW / f"{tag}.json").write_text(json.dumps(summary, indent=1, default=float))
    (OUTW / f"{tag}_pairs.json").write_text(json.dumps({s: pg for s, pg, _, _, _ in res}))
    print(json.dumps({k: v for k, v in summary.items() if k != "per_image_s"}, indent=1, default=float))


def register():
    """Write each registered configuration's manifest from the exported R files (all 80 must be there). Prints the
    SHA-256 to pin in the configuration json."""
    stems = [s for _, s in SBR.jobs()]
    for arm, cfg in configs().items():
        ent = {}
        for s in stems:
            rec = json.loads((OUTW / arm / f"{s}.json").read_text())
            R = np.load(OUTW / arm / f"{s}.npz")["R"]
            e = WE.entry(R)
            if e != rec["entry"] or rec["weight_config"]["param_hash"] != cfg["param_hash"]:
                raise SystemExit(f"{arm}/{s}: file differs from its export record")
            ent[s] = dict(e, file_sha256=WE.sha(OUTW / arm / f"{s}.npz"))
        h = WE.write_manifest(cfg, ent, WE.CODEBASE / cfg["reference"]["manifest"])
        print(arm, h)


def verify(arm, stems):
    """Recompute R from the configuration's params and gate it against its pinned manifest."""
    cfg = WE.load_weight_config(CFG_DIR / f"{arm}.json")
    out = {}
    for s in stems:
        if arm == "b_disc_cand":
            R, _ = R_b(s, cfg["params"])
        elif arm == "e_sobel_cont":
            R, _ = R_e(s, cfg["params"])
        else:
            D = SG.image_data(s)
            Rr, _, raw = CF.ridge_inputs(s, D)
            R = R_c(raw, Rr, cfg["params"]) if arm == "c_disc_conf" else R_d(s, Rr, cfg["params"])[0]
        out[s] = WE.registered_gate(cfg, s, R)
    print(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("export", "register", "verify"))
    ap.add_argument("--stems", nargs="*")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--arm")
    a = ap.parse_args()
    if a.cmd == "export":
        export(a.stems, a.workers)
    elif a.cmd == "register":
        register()
    else:
        verify(a.arm, a.stems or ["taiwei_cui_075"])


if __name__ == "__main__":
    main()
