#!/usr/bin/env python3
"""d-perp study, Phase 2 follow-up (owner): volume-matched REPLACE point, catch-and-price, lambda-free reporting.

    illumination_edge/run.sh dperp/p2y.py vm     [--workers 8]   # find t: S_A REPLACE base material = H29's (882,184 px over
                                                                  # the 46), run that arm -> pairs.csv columns sa_rep_vm_*
    illumination_edge/run.sh dperp/p2y.py catch                  # catch-and-price -> outputs/dperp/p2y_catch.json
    illumination_edge/run.sh dperp/p2y.py lam                    # break-even lambda, D(lambda) curves -> outputs/dperp/p2y_lam.json

vm: S_A REPLACE base material is non-increasing in t (every gate is a threshold on t followed by a minimum-size rule on a
  subset), so the per-image counts on a dense t grid (geometric, 0.002-0.12, 400 values) are summed over the 46 and the
  crossing of 882,184 is interpolated linearly between the two bracketing grid values. If even the smallest grid t
  stays below 882,184 (the channel's own gates cap its volume), the maximum-volume point (smallest t) is run instead and
  labelled so, with the ungated fine-ridge volumes as the diagnostic. The arm at that t is run like every
  grid arm (p2x channel, then p2.finish, p2.cells); its realised volume is reported. Label: post hoc sensitivity, not
  adoption-eligible.
catch (vs the working default; pass/fail primary, continuous alongside; |s(4)| weights; image bootstrap 2000 draws seed 0):
  m pairs, per stratum (lightness-like / chromatic): newly caught = relaxed under the default, not under the arm
  (pass/fail: wrel_long 1 -> 0; continuous: the decrease of relax_long), newly lost = the reverse; counts and weighted shares
  of the stratum's weight; delta confusion = lost - caught. i/b pairs (price): newly un-relaxed (wrel 1 -> 0; continuous:
  the decrease of relax) and newly relaxed, overall, by |d_par| tertile (Phase 1 cuts) and glossy / non-glossy; delta
  recall = gained - lost. Exchange rate per stratum = delta confusion_stratum / delta recall.
lam: for every Phase 2 arm (incumbent allowance ablation a0, a003; the 40 grid arms; sa_rep_vm): break-even lambda =
  delta recall / delta confusion (pass/fail and continuous) with a percentile CI, and D(lambda) on lambda in [0, 2] (step
  0.05) with pointwise bands; total weights W_m and W_ib over the 46. lambda = 0.25 stays the recorded primary.
Aggregates only (counts and shares).
"""

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor

import dpcommon as P

sys.path.insert(0, str(P.IE / "study1"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import p0  # noqa: E402
import p2  # noqa: E402
import p2x  # noqa: E402

H29_PX = 882184
TGRID = np.geomspace(0.002, 0.12, 400)
NB, SEED = 2000, 0
LAMS = np.round(np.arange(0, 2.0001, 0.05), 2)


# ---------------------------------------------------------------- volume-matched point
def _vol_one(job):
    cv2.setNumThreads(1)
    setname, stem = job
    img, isd, raw, gw = p2.load_inputs(setname, stem)
    ch = p2x.Channel(p2x.channel_maps(img, isd, p2x.SIG_F), p2x.coarse_maps(img, isd), "S_A")
    return [int(ch.material(t).sum()) for t in TGRID]


UNGATED_T = (0.002, 0.089221, 0.17543)


def _ungated_one(job):
    """Fine S_A ridge pixels > t in pieces >= 10 px, without the coarse confirmation (diagnostic of the volume cap)."""
    cv2.setNumThreads(1)
    setname, stem = job
    img, isd, raw, gw = p2.load_inputs(setname, stem)
    ch = p2x.Channel(p2x.channel_maps(img, isd, p2x.SIG_F), p2x.coarse_maps(img, isd), "S_A")
    return [int(p2x.min_len(ch.f_ridge & (ch.f_val > t)).sum()) for t in UNGATED_T]


def _vm_run_one(job):
    cv2.setNumThreads(1)
    setname, stem, t = job
    img, isd, raw, gw = p2.load_inputs(setname, stem)
    ch = p2x.Channel(p2x.channel_maps(img, isd, p2x.SIG_F), p2x.coarse_maps(img, isd), "S_A")
    base = ch.material(t)
    il, m1, _ = p2.finish(img, isd, raw, gw, base)
    out = P.OUT / "arms_x_vm"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{stem}.npz", illum=il, material=m1, material_base=base)
    rows = []
    for t_, x in p2.cells(setname, stem, il, gw).items():
        r = dict(set=setname, image=stem, t=t_)
        for k in ("wrel", "wrel_long", "relax", "relax_long", "hit"):
            r[f"sa_rep_vm_{k}"] = int(x[k]) if isinstance(x[k], bool) else x[k]
        rows.append(r)
    return int(base.sum()), int(il.sum()), rows


def cmd_vm(a):
    P.check_frozen()
    jobs = P.all_jobs()
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        V = np.array(list(ex.map(_vol_one, jobs)))
    tot = V.sum(0)
    info = dict(h29_px=H29_PX, grid_min_t=float(TGRID[0]), volume_at_grid_min=int(tot[0]), volume_at_t_0089=int(np.interp(0.089221, TGRID, tot)))
    np.save(P.OUT / "p2y_vm_volume_curve.npy", np.vstack([TGRID, tot]))
    if tot[0] < H29_PX:
        # H29's volume is not reachable: the channel's volume is capped by its own gates. Run the maximum-volume point
        # (the smallest grid t) instead, labelled as such; report the ungated volumes (no coarse confirmation).
        info["result"] = "H29 volume not reachable: maximum-volume point run instead (t = smallest grid value)"
        t_vm = float(TGRID[0])
        with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            ug = np.array(list(ex.map(_ungated_one, [(s, st) for s, st in jobs])))
        info["ungated_fine_ridge_minlen_px"] = {f"t={t}": int(v) for t, v in zip(UNGATED_T, ug.sum(0))}
        info["bracket"] = None
    else:
        j = int(np.flatnonzero(tot >= H29_PX).max())                   # last grid t with volume >= H29
        t0, t1, v0, v1 = TGRID[j], TGRID[j + 1], tot[j], tot[j + 1]
        t_vm = float(t0 + (v0 - H29_PX) / max(v0 - v1, 1) * (t1 - t0))
        info["bracket"] = [float(t0), float(t1), int(v0), int(v1)]
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_vm_run_one, [(s, st, t_vm) for s, st in jobs]))
    p0.merge_pairs_csv([r for _, _, rr in res for r in rr])
    info.update(t_vm=t_vm, realised_base_px=sum(x[0] for x in res), realised_illum_px=sum(x[1] for x in res),
                label="post hoc sensitivity, not adoption-eligible",
                flat_surface_dperp_p50_p90=[0.0180, 0.0859])
    (P.OUT / "p2y_vm.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


# ---------------------------------------------------------------- shared
def rows():
    R = []
    for r in p0.read_pairs_csv().values():
        d = dict(r)
        d["w4"], d["dpar"] = float(r["w4"]), float(r["dpar"])
        R.append(d)
    imgs = sorted({r["image"] for r in R})
    ix = {s: i for i, s in enumerate(imgs)}
    M = np.vstack([np.ones(len(imgs)), np.random.default_rng(SEED).multinomial(len(imgs), np.full(len(imgs), 1 / len(imgs)), size=NB)])
    Wm = M[:, [ix[r["image"]] for r in R]] * np.array([r["w4"] for r in R])[None]
    return R, Wm


def ci(x):
    x = np.asarray(x, float)
    f = x[1:][np.isfinite(x[1:])]
    return [float(x[0]), float(np.percentile(f, 2.5)) if len(f) else None, float(np.percentile(f, 97.5)) if len(f) else None]


def col(R, arm, key):
    return np.array([float(r[f"{arm}_{key}"]) if arm != "def" else float(r[f"def_{key}"]) for r in R])


# ---------------------------------------------------------------- catch-and-price
def catch_arm(R, Wm, arm):
    typ = np.array([r["type"] for r in R])
    st = np.array([r["m_stratum"] for r in R])
    gl = np.array([r["glossy"] == "1" for r in R])
    ib = np.isin(typ, ["i", "b"])
    cuts = np.percentile([abs(r["dpar"]) for r in R if r["type"] in ("i", "b")], [100 / 3, 200 / 3])
    adp = np.array([abs(r["dpar"]) for r in R])
    terc = np.digitize(adp, cuts)                                        # 0, 1, 2
    out = {}
    for form, (fr, fc) in p2.FORMS.items():
        e = {}
        # m side
        c0, c1 = col(R, "def", fc), col(R, arm, fc)
        dec, inc = np.maximum(c0 - c1, 0), np.maximum(c1 - c0, 0)
        for sname in ("lightness", "chromatic"):
            mk = (typ == "m") & (st == sname)
            W = (Wm * mk).sum(1)
            caught = (Wm * mk * dec).sum(1) / W
            lost = (Wm * mk * inc).sum(1) / W
            e[f"m_{sname}"] = dict(n=int(mk.sum()), n_caught=int((mk & (dec > 1e-9)).sum()), n_lost=int((mk & (inc > 1e-9)).sum()),
                                   caught_share=ci(caught), lost_share=ci(lost), d_conf=ci(lost - caught), _d=lost - caught)
        mk = typ == "m"
        W = (Wm * mk).sum(1)
        e["m_all"] = dict(n=int(mk.sum()), d_conf=ci(((Wm * mk * inc).sum(1) - (Wm * mk * dec).sum(1)) / W))
        # i/b side (price)
        r0, r1 = col(R, "def", fr), col(R, arm, fr)
        unrel, rel = np.maximum(r0 - r1, 0), np.maximum(r1 - r0, 0)

        def price(mask):
            W_ = (Wm * mask).sum(1)
            lo = (Wm * mask * unrel).sum(1) / W_
            ga = (Wm * mask * rel).sum(1) / W_
            return dict(n=int(mask.sum()), n_unrelaxed=int((mask & (unrel > 1e-9)).sum()), n_newly_relaxed=int((mask & (rel > 1e-9)).sum()),
                        unrelaxed_share=ci(lo), newly_relaxed_share=ci(ga), d_recall=ci(ga - lo)), ga - lo

        e["ib_all"], drec = price(ib)
        for j in range(3):
            e[f"ib_T{j + 1}"], _ = price(ib & (terc == j))
        e["ib_glossy"], _ = price(ib & gl)
        e["ib_non_glossy"], _ = price(ib & ~gl)
        for sname in ("lightness", "chromatic"):
            with np.errstate(divide="ignore", invalid="ignore"):
                e[f"exchange_{sname}"] = ci(e[f"m_{sname}"]["_d"] / drec)
            del e[f"m_{sname}"]["_d"]
        out[form] = e
    return out


def catch_arms():
    return [f"sa_or_{j}" for j in range(8)] + [f"sa_rep_{j}" for j in range(8)] + ["sa_rep_vm"]


def cmd_catch(a):
    R, Wm = rows()
    res = {arm: catch_arm(R, Wm, arm) for arm in catch_arms()}
    G = json.loads((P.OUT / "p2_grids.json").read_text())["S_A"]["grid"]
    vm = json.loads((P.OUT / "p2y_vm.json").read_text())
    res["_thresholds"] = {**{f"sa_or_{j}": g["t"] for j, g in enumerate(G)}, **{f"sa_rep_{j}": g["t"] for j, g in enumerate(G)}, "sa_rep_vm": vm["t_vm"]}
    (P.OUT / "p2y_catch.json").write_text(json.dumps(res, indent=1))
    print("written", P.OUT / "p2y_catch.json")


# ---------------------------------------------------------------- lambda-free
def cmd_lam(a):
    R, Wm = rows()
    typ = np.array([r["type"] for r in R])
    ib, m = np.isin(typ, ["i", "b"]), typ == "m"
    arms = ["a0", "a003"] + [n for n, _, _ in p2x.arm_names()] + ["sa_rep_vm"]
    res = dict(W_ib=float(Wm[0][ib].sum()), W_m=float(Wm[0][m].sum()), n_ib=int(ib.sum()), n_m=int(m.sum()), lams=LAMS.tolist(), arms={})
    for arm in arms:
        e = {}
        for form, (fr, fc) in p2.FORMS.items():
            drec = (Wm * ib * (col(R, arm, fr) - col(R, "def", fr))).sum(1) / (Wm * ib).sum(1)
            dcon = (Wm * m * (col(R, arm, fc) - col(R, "def", fc))).sum(1) / (Wm * m).sum(1)
            with np.errstate(divide="ignore", invalid="ignore"):
                be = np.where(np.abs(dcon) > 1e-12, drec / dcon, np.nan)
            D = drec[:, None] - LAMS[None] * dcon[:, None]
            e[form] = dict(d_recall=ci(drec), d_conf=ci(dcon), break_even=ci(be),
                           same_sign_share=float(np.mean(np.sign(drec[1:]) == np.sign(dcon[1:]))),
                           D=D[0].tolist(), D_lo=np.percentile(D[1:], 2.5, 0).tolist(), D_hi=np.percentile(D[1:], 97.5, 0).tolist())
        res["arms"][arm] = e
    (P.OUT / "p2y_lam.json").write_text(json.dumps(res, indent=1))
    print("W_ib", res["W_ib"], "W_m", res["W_m"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("vm")
    s.add_argument("--workers", type=int, default=8)
    sub.add_parser("catch")
    sub.add_parser("lam")
    a = ap.parse_args()
    dict(vm=cmd_vm, catch=cmd_catch, lam=cmd_lam)[a.cmd](a)


if __name__ == "__main__":
    main()
