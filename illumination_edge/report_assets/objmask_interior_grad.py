"""Object masks: where log L steps inside the SAM 3 mask (owner 2026-12-15; read-only on existing solves; val only; any
numpy + scipy + cv2 + matplotlib env):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file> [variant ...]

Objects: gade_surabhi_008 dark grey car and bin, plus amir_adnan_037 silver and blue cars when asked for (the default is the
two 008 objects); mask = the object's best SAM 3 instance at score >= 0.5. Variants (default): stored, split (t 0.5,
shift 0), lit6 (illumination-edge term off on lit-side outline segments, +-6 px); the combo arms (matoff: lit6 + material term
off inside rigid-object masks; q050: lit6 + anchor quantile 0.5 inside them) and "interior" are added when their solves exist.
- |grad log L|: mean-channel log L, central differences (numpy.gradient), magnitude per pixel.
- Search set: mask pixels more than 2 px inside the outline (signed distance < -2), so the outline itself (the +-2 px band)
  is excluded and only interior steps are found.
- The 10 largest: greedy, each pick suppresses pixels within 10 px.
- Step size at a pick: log L at p + 3 n minus log L at p - 3 n, n = the unit gradient direction (bilinear sampling).
- Smoothness weight there: the w the solve used (stored bundle w for stored / split; the variant's map otherwise).
- Profile along the outline normal: mean log L per signed-distance bin from -40 (inside) to +12, lit-side and shadow-side
  segments (objmask_segments).
Writes OUT/objmask/interior_grad/grad.json, grad.md, <stem>_<object>_picks.png (numbered picks on the input crop, one
panel per variant, for reading by eye) and <stem>_<object>_profile40.png.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402
import objmask_segments as SG  # noqa: E402
import objmask_profiles as PR  # noqa: E402

OBJS_DEFAULT = [("gade_surabhi_008", "dark_grey_car"), ("gade_surabhi_008", "dark_bin")]
OM = MT.OUT / "objmask"
BINS40 = list(range(-40, 0)) + list(range(1, 13))
N_PICK, SUPP, RIM = 10, 10.0, 2.0


def variant_dirs(stem):
    d = {"stored": MT.stored_run("cfg3", stem), "split": OM / "solves" / "t0.5_s+0" / stem,
         "lit6": OM / "outline_lit" / "solves" / "lit6" / stem, "matoff": OM / "combo" / "solves" / "matoff" / stem,
         "q050": OM / "combo" / "solves" / "q050" / stem, "interior": OM / "interior" / "solves" / "interior" / stem}
    return {k: v for k, v in d.items() if (v / f"{stem}_optimum.npz").exists()}


def wmap(stem, v, b):
    if v in ("stored", "split"):
        return b["w"].astype(np.float64)
    f = {"lit6": OM / "outline_lit" / "work" / f"{stem}_lit6.npz", "matoff": OM / "combo" / "work" / f"{stem}_matoff.npz",
         "q050": OM / "combo" / "work" / f"{stem}_q050.npz", "interior": OM / "interior" / "work" / f"{stem}_interior.npz"}[v]
    return np.load(f)["w"].astype(np.float64)


def bilinear(a, y, x):
    H, W = a.shape
    y, x = np.clip(y, 0, H - 1.001), np.clip(x, 0, W - 1.001)
    y0, x0 = int(y), int(x)
    fy, fx = y - y0, x - x0
    return (a[y0, x0] * (1 - fy) * (1 - fx) + a[y0 + 1, x0] * fy * (1 - fx) + a[y0, x0 + 1] * (1 - fy) * fx + a[y0 + 1, x0 + 1] * fy * fx)


def picks(mL, search):
    gy, gx = np.gradient(mL)
    g = np.hypot(gy, gx)
    cand = np.where(search, g, -1.0)
    out = []
    H, W = mL.shape
    yy, xx = np.mgrid[0:H, 0:W]
    for _ in range(N_PICK):
        i = int(np.argmax(cand))
        if cand.flat[i] <= 0:
            break
        y, x = divmod(i, W)
        n = np.array([gy[y, x], gx[y, x]]) / max(g[y, x], 1e-12)
        step = bilinear(mL, y + 3 * n[0], x + 3 * n[1]) - bilinear(mL, y - 3 * n[0], x - 3 * n[1])
        out.append(dict(x=int(x), y=int(y), grad=float(g[y, x]), step=float(step)))
        cand[(yy - y) ** 2 + (xx - x) ** 2 <= SUPP ** 2] = -1.0
    return out


def profile40(mL, valid, C):
    sdb = np.rint(C["sd"]).astype(int)
    near = valid & (sdb >= -40) & (sdb <= 12) & (sdb != 0)
    rr, cc = np.nonzero(near)
    seg = SG.segment_of(rr, cc, C)
    out = {}
    for name, sv in (("lit", 0), ("shadow", 1)):
        out[name] = {}
        for d in BINS40:
            sel = (sdb[rr, cc] == d) & (seg == sv)
            out[name][d] = float(mL[rr[sel], cc[sel]].mean()) if sel.sum() >= 5 else None
    return out


def main():
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    od = OM / "interior_grad"
    od.mkdir(parents=True, exist_ok=True)
    objs = OBJS_DEFAULT if not any(a.startswith("amir") for a in sys.argv[1:]) else PR.OBJS
    res = {}
    for stem, obj in objs:
        MT.split_guard(stem)
        m, valid, C, k = PR.object_setup(stem, obj)
        b = np.load(MT.bundle_dir("cfg3", stem) / f"{stem}.npz")
        search = m & (C["sd"] < -RIM) & valid
        lin = MT.load_linear(stem)
        inp = (np.clip(lin / np.percentile(lin, 99.5), 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
        rr, cc = np.nonzero(m)
        r0, r1 = max(0, rr.min() - 20), min(m.shape[0], rr.max() + 21)
        c0, c1 = max(0, cc.min() - 20), min(m.shape[1], cc.max() + 21)
        e = dict(instance=k, variants={})
        dirs = variant_dirs(stem)
        panels = []
        for v, d in dirs.items():
            mL = np.load(d / f"{stem}_optimum.npz")["log_L"].astype(np.float64).mean(-1)
            w = wmap(stem, v, b)
            P = picks(mL, search)
            for p in P:
                p["w"] = float(w[p["y"], p["x"]])
                p["depth_px"] = float(-C["sd"][p["y"], p["x"]])
            e["variants"][v] = dict(picks=P, profile40=profile40(mL, valid, C))
            # numbered picks on the input crop (scaled x3 for reading)
            t = inp[r0:r1, c0:c1].copy()
            olc = C["ol"][r0:r1, c0:c1]
            t[olc] = (255, 0, 255)
            s = 3
            t = cv2.resize(t, (t.shape[1] * s, t.shape[0] * s), interpolation=cv2.INTER_NEAREST)
            for i, p in enumerate(P):
                yy, xx = (p["y"] - r0) * s, (p["x"] - c0) * s
                cv2.circle(t, (xx, yy), 9, (255, 255, 0), 2)
                cv2.putText(t, str(i + 1), (xx + 10, yy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(t, v, (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            panels.append(t)
        cv2.imwrite(str(od / f"{stem}_{obj}_picks.png"), np.vstack(panels)[..., ::-1])
        res[f"{stem}/{obj}"] = e
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
        for ax, seg in zip(axes, ("lit", "shadow")):
            ax.axvspan(-6, 6, color="0.92")
            ax.axvspan(-2, 2, color="0.82")
            ax.axvline(0, color="0.4", lw=0.8)
            for v in e["variants"]:
                Pp = e["variants"][v]["profile40"][seg]
                xs = [d for d in BINS40 if Pp[d] is not None]
                ax.plot(xs, [Pp[d] for d in xs], marker=".", ms=2, lw=1.1, label=v)
            ax.set_title(f"{seg}-side segments", fontsize=9)
            ax.set_xlabel("signed distance from the outline (px; negative inside the mask)", fontsize=8)
        axes[0].set_ylabel("mean log L (mean channel)", fontsize=8)
        axes[1].legend(fontsize=7)
        fig.suptitle(f"{stem} {obj}: log L along the outline normal, -40 to +12 px; bands +-2 (dark), +-6 px (light)", fontsize=9)
        fig.tight_layout()
        fig.savefig(od / f"{stem}_{obj}_profile40.png", dpi=150)
        plt.close(fig)
    (od / "grad.json").write_text(json.dumps(res, indent=1, default=float))
    L = ["# Where log L steps inside the SAM 3 mask (val; read-only; information only)", "",
         "Search: mask pixels > 2 px inside the outline. Picks: 10 largest |grad log L| (mean channel), 10 px suppression. Step = log L(p + 3n)"
         " - log L(p - 3n) along the gradient. w = the solve's smoothness weight. depth = distance inside the outline (px).", ""]
    for k2, e in res.items():
        for v, x in e["variants"].items():
            L += [f"## {k2}, {v}", "", "| # | x | y | depth (px) | grad | step | w |", "|---|---|---|---|---|---|---|"]
            for i, p in enumerate(x["picks"]):
                L.append(f"| {i + 1} | {p['x']} | {p['y']} | {p['depth_px']:.0f} | {p['grad']:.3f} | {p['step']:+.2f} | {p['w']:.2f} |")
            L.append("")
        L += [f"### {k2}: profile, mean log L by signed distance (every 4 px; lit / shadow)", "",
              "| variant | seg | " + " | ".join(str(d) for d in range(-40, 13, 4) if d != 0) + " |", "|---|---|" + "---|" * len([d for d in range(-40, 13, 4) if d != 0])]
        for v, x in e["variants"].items():
            for seg in ("lit", "shadow"):
                Pp = x["profile40"][seg]
                L.append(f"| {v} | {seg} | " + " | ".join("-" if Pp.get(d) is None else f"{Pp[d]:.2f}" for d in range(-40, 13, 4) if d != 0) + " |")
        L.append("")
    (od / "grad.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
