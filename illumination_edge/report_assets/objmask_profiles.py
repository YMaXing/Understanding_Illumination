"""Object masks: log L profiles across the SAM 3 outlines (owner 2026-12-15; read-only on existing solves; val only; any
numpy + scipy env):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

For the four criterion objects (gade_surabhi_008 dark grey car and bin, amir_adnan_037 silver and blue cars): mask = the
object's best SAM 3 instance at score >= 0.5 (objmask_check.py), outline and shadow-side / lit-side segments from
objmask_segments.classify (illumination-edge nodes of the stored bundle; log I = log R + log L of the stored solve).
Variants (whichever exist): stored (configuration 3), split (t 0.5, shift 0), mat (rigid outlines as material edges, =
pin1.0), pin0.25, pin0.5, lit2, lit6 (illumination term off on lit-side outline segments, +-2 / +-6 px).
Profile: mean of mean-channel log L over valid pixels, per signed-distance bin from the outline (rounded Euclidean
distance; -12 ... -1 inside the mask, +1 ... +12 outside), each pixel counted in the segment type of its nearest outline
pixel. Per variant and segment type:
- total step = mean profile over +6..+12 minus mean over -12..-6 (L outside minus L inside);
- where it steps: the largest jump between consecutive bins (its position = the midpoint of the two bins, and its size);
- how much of it happens close to the outline: step across +-2 px (P(+2) - P(-2)) and across +-6 px (P(+6) - P(-6)), in
  log L units, and as shares of the total when |total| >= 0.2 (smaller totals make shares meaningless).
Also the share of each object's outline that is shadow-side.
Writes OUT/objmask/outline/profiles.json and profiles.md.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402
import objmask_segments as SG  # noqa: E402

OBJS = [("gade_surabhi_008", "dark_grey_car"), ("gade_surabhi_008", "dark_bin"), ("amir_adnan_037", "silver_car"), ("amir_adnan_037", "blue_car")]
BINS = list(range(-12, 0)) + list(range(1, 13))
OM = MT.OUT / "objmask"


def variant_dirs(stem):
    out = {"stored": MT.stored_run("cfg3", stem), "split": OM / "solves" / "t0.5_s+0" / stem}
    for v in ("mat", "pin0.25", "pin0.5"):
        out[v] = OM / "outline" / "solves" / v / stem
    for v in ("lit2", "lit6"):
        out[v] = OM / "outline_lit" / "solves" / v / stem
    return {k: d for k, d in out.items() if (d / f"{stem}_optimum.npz").exists()}


def object_setup(stem, obj):
    chk = json.loads((OM / "check" / "sam3" / "check.json").read_text())
    k = chk[f"{stem}/{obj}"]["t0.5"]["best"]
    z = np.load(OM / "masks" / "sam3" / f"{stem}.npz")
    m = z["masks"][k]
    b = np.load(MT.bundle_dir("cfg3", stem) / f"{stem}.npz")
    valid = ~(b["region/mask/sky"].astype(bool) | b["region/mask/saturated"].astype(bool))
    s = np.load(MT.stored_run("cfg3", stem) / f"{stem}_optimum.npz")
    mI = (s["log_R"].astype(np.float64) + s["log_L"]).mean(-1)
    C = SG.classify(m, mI, valid, SG.step_map(b))
    return m, valid, C, int(k)


def profile(mL, valid, C):
    sdb = np.rint(C["sd"]).astype(int)
    near = valid & (np.abs(sdb) <= 12) & (sdb != 0)
    rr, cc = np.nonzero(near)
    seg = SG.segment_of(rr, cc, C)
    out = {}
    for name, sv in (("lit", 0), ("shadow", 1)):
        P = {}
        for d in BINS:
            sel = (sdb[rr, cc] == d) & (seg == sv)
            P[d] = float(mL[rr[sel], cc[sel]].mean()) if sel.sum() >= 5 else None
        out[name] = P
    return out


def metrics(P):
    if any(P[d] is None for d in BINS):
        return None
    inner = np.mean([P[d] for d in range(-12, -5)])
    outer = np.mean([P[d] for d in range(6, 13)])
    tot = outer - inner
    jumps = [(BINS[i], BINS[i + 1], P[BINS[i + 1]] - P[BINS[i]]) for i in range(len(BINS) - 1)]
    a, b2, j = max(jumps, key=lambda t: abs(t[2]))
    big = abs(tot) >= 0.2
    return dict(total=float(tot), jump_at=(a + b2) / 2, jump=float(j), step_pm2=float(P[2] - P[-2]), step_pm6=float(P[6] - P[-6]),
                share_pm2=float((P[2] - P[-2]) / tot) if big else None, share_pm6=float((P[6] - P[-6]) / tot) if big else None)


def main():
    res = {}
    for stem, obj in OBJS:
        MT.split_guard(stem)
        m, valid, C, k = object_setup(stem, obj)
        e = dict(instance=k, outline_px=C["n_outline"], share_shadow=C["share_shadow"], ring_thr=C["ring_thr"], variants={})
        for v, d in variant_dirs(stem).items():
            mL = np.load(d / f"{stem}_optimum.npz")["log_L"].astype(np.float64).mean(-1)
            P = profile(mL, valid, C)
            e["variants"][v] = dict(profile=P, lit=metrics(P["lit"]), shadow=metrics(P["shadow"]))
        res[f"{stem}/{obj}"] = e
    od = OM / "outline"
    (od / "profiles.json").write_text(json.dumps(res, indent=1, default=float))
    L = ["# log L across the SAM 3 outlines: lit-side vs shadow-side segments (val; information only)", "",
         "Total step = mean log L over +6..+12 px (outside) minus -12..-6 px (inside). Largest jump: between consecutive 1-px bins"
         " (position = midpoint; 0 = the outline). Steps across +-2 / +-6 px: P(+2) - P(-2), P(+6) - P(-6) (shares of the total only"
         " when |total| >= 0.2).", "",
         "| object | outline px | shadow-side share |", "|---|---|---|"]
    for k2, e in res.items():
        L.append(f"| {k2} | {e['outline_px']} | {e['share_shadow']:.2f} |")
    for seg in ("lit", "shadow"):
        L += ["", f"## {seg}-side segments", "", "| object | variant | total step | largest jump at (px) | jump | step across +-2 (share) | step across +-6 (share) |",
              "|---|---|---|---|---|---|---|"]
        for k2, e in res.items():
            for v, x in e["variants"].items():
                mm = x[seg]
                if mm is None:
                    L.append(f"| {k2} | {v} | - | - | - | - | - |")
                    continue
                f = lambda q: "-" if q is None else f"{q:.2f}"  # noqa: E731
                L.append(f"| {k2} | {v} | {mm['total']:+.2f} | {mm['jump_at']:+.1f} | {mm['jump']:+.2f} | {mm['step_pm2']:+.2f} ({f(mm['share_pm2'])}) | "
                         f"{mm['step_pm6']:+.2f} ({f(mm['share_pm6'])}) |")
    (od / "profiles.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
