"""Texture share beta of log L on val (diagnostic, not part of S; registered 87fbe15, METRICS.md "Diagnostics (not part
of S)"). da3 env, read-only on pipeline_study and the solves; val images only (no test-split image or result).

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python texture_share.py compute   # beta, M shares, checks -> json/csv
    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python texture_share.py report    # pooled tables + bootstrap CIs
    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python texture_share.py figures   # M pictures, L crop figure

beta = sum_M sum_c HP(lL) HP(lI) / sum_M sum_c HP(lI)^2, HP(x) = x - G_sigma * x (per channel; scipy gaussian_filter,
mode reflect, truncate 4). M = (edge distance > k) & evaluator-valid & 9x9 valid fraction >= 0.70. Edge sets: coarse
E_c (RMS over channels of |np.gradient(G_sc * lI)| >= t-th percentile over valid pixels) and the raw step mask.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

from ra_common import OUT, PROJECT, Part

PS = PP.root("pipeline_study")
CFG3_DIR = PP.legacy("codebase") / "training" / "outputs" / "phase7m" / "M" / "batch_cfg3"
E2E = PP.legacy("codebase") / "training" / "outputs" / "phase7m" / "M" / "e2e_cfg3"
ARMS = [("cfg3", "cfg3.batch20k", None), ("d", "final.d_long", "d_soft_conf.g_none.r_frozen"),
        ("c", "info.c_long", "c_disc_conf.g_none.r_frozen")]
ARM_NAME = {"cfg3": "configuration 3", "d": "d", "c": "c"}
SIGMAS = (1, 2, 4)
KS = (5, 10, 20)
MASKS = ("coarse_sc4_t90", "coarse_sc4_t95", "coarse_sc8_t90", "coarse_sc8_t95", "raw_step")
PRIMARY = ("coarse_sc4_t90", 2, 10)
EPS_DN, SAT_DN, PATCH_R, MIN_FRAC = 0, 65000, 4, 0.70
SEED, NBOOT = 20261213, 10000
BAD = "taiwei_cui_084"
D = OUT / "texture_share"
GF = dict(mode="reflect", truncate=4.0)


def load_res(P):
    return P.json(PS / "eval" / "stage6" / "results.json", "87f7ae3", "0cbee1117ae97fe52dc5")


def solve_path(res, run, bundle, stem):
    chk = res["checks"][run][stem]
    if bundle is None:
        f = CFG3_DIR / stem / f"{stem}_optimum.npz"
    else:
        f = PS / "runs" / (bundle + (".cap40k" if chk["it"] == 40000 else "")) / stem / f"{stem}_optimum.npz"
        oj = json.loads((f.parent / f"{stem}_optimum.json").read_text())
        assert oj["it"] == chk["it"] and oj["arm"] == bundle, (stem, run)
    return f, chk


def load_image(stem):
    img = Path(json.loads((PS / "runs" / ARMS[1][2] / stem / f"{stem}_optimum.json").read_text())["inputs"]["image"])
    I = cv2.cvtColor(cv2.imread(str(img), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB)
    assert I.dtype == np.uint16 and I.ndim == 3
    return img, I


def masks_for(I, lI, stem):
    """valid & guard, and the edge sets per mask name (image-only, arm-independent)."""
    valid = np.all(I > EPS_DN, axis=-1) & np.all(I < SAT_DN, axis=-1)
    cnt = ndi.correlate(valid.astype(np.int32), np.ones((2 * PATCH_R + 1,) * 2, np.int32), mode="constant", cval=0)
    guard = cnt >= MIN_FRAC * (2 * PATCH_R + 1) ** 2 - 1e-9  # out-of-image pixels count as invalid
    base = valid & guard
    edges = {}
    for sc in (4, 8):
        q2 = np.zeros(lI.shape[:2])
        for c in range(3):
            gy, gx = np.gradient(ndi.gaussian_filter(lI[..., c], sc, **GF))
            q2 += gy ** 2 + gx ** 2
        q = np.sqrt(q2 / 3)
        for t in (90, 95):
            edges[f"coarse_sc{sc}_t{t}"] = q >= np.percentile(q[valid], t)
    edges["raw_step"] = np.load(E2E / stem / "det" / "step_raw" / f"{stem}.npz")["illum"].astype(bool)
    assert edges["raw_step"].shape == valid.shape
    Ms = {}
    for m in MASKS:
        dist = ndi.distance_transform_edt(~edges[m])
        for k in KS:
            Ms[(m, k)] = (dist > k) & base
    return valid, base, edges, Ms


def hp(x, s):
    return np.stack([x[..., c] - ndi.gaussian_filter(x[..., c], s, **GF) for c in range(3)], axis=-1)


def beta(hL, hI, M):
    return float((hL[M] * hI[M]).sum() / (hI[M] ** 2).sum())


def compute():
    P = Part("texture_share", "Texture share beta of log L on val (diagnostic; configuration 3, d, c)")
    res = load_res(P)
    val = res["scopes"]["val"]["images"]
    assert len(val) == 20 and BAD in val
    D.mkdir(parents=True, exist_ok=True)
    out = dict(registration="87fbe15", val=val, scopes={k: res["scopes"][k]["images"] for k in ("val", "val_without_084", "the42", "the38")},
               images={})
    for stem in val:
        img, I = load_image(stem)
        P.src(img, "canonical image")
        lI = np.log(np.maximum(I.astype(np.float64), 1.0))
        valid, base, edges, Ms = masks_for(I, lI, stem)
        P.src(E2E / stem / "det" / "step_raw" / f"{stem}.npz", "step detector cache (raw)")
        rec = dict(n_valid=int(valid.sum()), n_base=int(base.sum()), edge_share={m: float(edges[m][valid].mean()) for m in MASKS},
                   M_share={f"{m}|k{k}": float(Ms[(m, k)].sum() / valid.sum()) for m in MASKS for k in KS},
                   beta={}, trivial={}, sum_identity={}, solves={})
        sols = {}
        for k_, run, bundle in ARMS:
            f, chk = solve_path(res, run, bundle, stem)
            P.src(f, "Stage 6 solve (read-only)")
            z = np.load(f)
            lL, lR = z["log_L"].astype(np.float64), z["log_R"].astype(np.float64)
            assert lL.shape == lI.shape
            sols[k_] = lL
            rec["solves"][k_] = dict(file=str(f), it=chk["it"])
            r = np.abs(lR + lL - lI)
            rec["sum_identity"][k_] = {f"{m}|k{k}": float(r[Ms[(m, k)]].max()) for m in MASKS for k in KS}
            rec["sum_identity"][k_]["all_valid"] = float(r[valid].max())
        for s in SIGMAS:
            hI = hp(lI, s)
            hLs = {k_: hp(sols[k_], s) for k_ in sols}
            for m in MASKS:
                for k in KS:
                    M = Ms[(m, k)]
                    key = f"{m}|s{s}|k{k}"
                    rec["beta"][key] = {k_: beta(hLs[k_], hI, M) for k_ in sols}
                    rec["trivial"][key] = dict(zero=beta(np.zeros_like(hI), hI, M), ident=beta(hI, hI, M))
        out["images"][stem] = rec
        b = rec["beta"]["coarse_sc4_t90|s2|k10"]
        print(f"{stem}: M share {rec['M_share']['coarse_sc4_t90|k10']:.3f}  beta cfg3 {b['cfg3']:.3f} d {b['d']:.3f} c {b['c']:.3f}", flush=True)
    (D / "beta.json").write_text(json.dumps(out, indent=1))
    P.notes.append("compute: beta.json written")
    P.write()


# ------------------------------------------------------------------------------------------------ report
def boot_sets(scopes):
    rng = np.random.default_rng(SEED)  # one generator; index sets drawn once per scope, in this fixed order
    return {sc: rng.integers(0, len(st), size=(NBOOT, len(st))) for sc, st in scopes.items()}


def f3(x, sign=False):
    s = f"{x:+.3f}" if sign else f"{x:.3f}"
    return s.replace("-", "−")


def report():
    j = json.loads((D / "beta.json").read_text())
    S = j["scopes"]
    scopes = {"val": S["val"], "val_without_084": S["val_without_084"], "the42": S["the42"],
              "the42_without_084": [s for s in S["the42"] if s != BAD], "the38": S["the38"]}
    assert scopes["val_without_084"] == [s for s in S["val"] if s != BAD]
    idx = boot_sets(scopes)
    settings = [f"{m}|s{s}|k{k}" for m in MASKS for s in SIGMAS for k in KS]
    pooled = {}
    for sc, st in scopes.items():
        pooled[sc] = {}
        for key in settings:
            B = {a: np.array([j["images"][s]["beta"][key][a] for s in st]) for a in ("cfg3", "d", "c")}
            row = {}
            for a in B:
                row[a] = dict(mean=float(B[a].mean()), ci=[float(v) for v in np.percentile(B[a][idx[sc]].mean(1), [2.5, 97.5])])
            for name, (x, y) in {"d-cfg3": ("d", "cfg3"), "c-cfg3": ("c", "cfg3"), "d-c": ("d", "c")}.items():
                dv = B[x] - B[y]
                bm = dv[idx[sc]].mean(1)
                row[name] = dict(mean=float(dv.mean()), ci=[float(v) for v in np.percentile(bm, [2.5, 97.5])],
                                 n_pos=int((dv > 0).sum()), n=len(dv))
            pooled[sc][key] = row
    # checks
    tz = max(abs(r["trivial"][k]["zero"]) for r in j["images"].values() for k in settings)
    ti = max(abs(r["trivial"][k]["ident"] - 1) for r in j["images"].values() for k in settings)
    sid = {a: max(r["sum_identity"][a]["all_valid"] for r in j["images"].values()) for a in ("cfg3", "d", "c")}
    summ = dict(seed=SEED, n_boot=NBOOT, primary="coarse_sc4_t90|s2|k10", pooled=pooled,
                checks=dict(trivial_zero_max_abs=tz, trivial_ident_max_abs_err=ti, trivial_pass=bool(tz <= 1e-12 and ti <= 1e-12),
                            sum_identity_max_abs_all_valid=sid))
    (D / "pooled.json").write_text(json.dumps(summ, indent=1))

    # ---- tables
    lines = ["# Texture share β of log L on val (diagnostic, not part of S; registration 87fbe15)", "",
             f"Bootstrap: percentile, {NBOOT:,} resamples over images, numpy default_rng({SEED}), index sets drawn once per scope "
             "(order val, val without 084, the 42, the 42 without 084, the 38) and shared by every arm, contrast and setting.",
             "Primary readout: coarse sc4 t90, σ 2, k 10. n+ = images with a positive per-image difference.", "",
             f"Checks: trivial log L = 0 gives max |β| {tz:.1e}; log L = log I gives max |β − 1| {ti:.1e} (bar 1e-12: "
             f"{'pass' if summ['checks']['trivial_pass'] else 'FAIL'}). Max |log R + log L − log I| over valid pixels: "
             + ", ".join(f"{ARM_NAME[a]} {v:.2e}" for a, v in sid.items()) + ".", ""]
    scn = {"val": "val (20)", "val_without_084": "val without 084 (19)", "the42": "the 42 (val, 10)",
           "the42_without_084": "the 42 without 084 (9)", "the38": "the 38 (val, 10)"}

    def block(title, keys):
        L = [f"## {title}", "", "| scope | setting | cfg3 | d | c | d − cfg3 [95 % CI] (n+) | c − cfg3 [95 % CI] (n+) | d − c [95 % CI] (n+) |",
             "|---|---|---|---|---|---|---|---|"]
        for sc in scopes:
            for key in keys:
                r = pooled[sc][key]
                cells = [f"{f3(r[a]['mean'])}" for a in ("cfg3", "d", "c")]
                for nm in ("d-cfg3", "c-cfg3", "d-c"):
                    q = r[nm]
                    cells.append(f"{f3(q['mean'], True)} [{f3(q['ci'][0], True)}, {f3(q['ci'][1], True)}] ({q['n_pos']}/{q['n']})")
                L.append(f"| {scn[sc]} | {key.replace('|', ' ')} | " + " | ".join(cells) + " |")
        return L + [""]

    lines += block("Primary setting", ["coarse_sc4_t90|s2|k10"])
    for m in MASKS:
        lines += block(f"All σ × k, mask {m}", [f"{m}|s{s}|k{k}" for s in SIGMAS for k in KS])
    (D / "pooled.md").write_text("\n".join(lines))

    # per-image tables (csv: every setting; md: primary + per mask at σ 2 k 10)
    with open(D / "per_image_beta.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "set", "mask", "sigma", "k", "M_share_of_valid", "beta_cfg3", "beta_d", "beta_c", "d_minus_cfg3", "c_minus_cfg3", "d_minus_c"])
        for s in S["val"]:
            r = j["images"][s]
            st = "42" if s in S["the42"] else "38"
            for m in MASKS:
                for sg in SIGMAS:
                    for k in KS:
                        b = r["beta"][f"{m}|s{sg}|k{k}"]
                        w.writerow([s, st, m, sg, k, f"{r['M_share'][f'{m}|k{k}']:.4f}", *(f"{b[a]:.5f}" for a in ("cfg3", "d", "c")),
                                    f"{b['d'] - b['cfg3']:+.5f}", f"{b['c'] - b['cfg3']:+.5f}", f"{b['d'] - b['c']:+.5f}"])
    with open(D / "M_share.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "set", "n_valid"] + [f"{m}|k{k}" for m in MASKS for k in KS])
        for s in S["val"]:
            r = j["images"][s]
            w.writerow([s, "42" if s in S["the42"] else "38", r["n_valid"]] + [f"{r['M_share'][f'{m}|k{k}']:.4f}" for m in MASKS for k in KS])
    pl = ["# Per-image β (σ 2, k 10) and M share", "", "084 is outside the decision scope. Every setting is in per_image_beta.csv.", ""]
    for m in MASKS:
        pl += [f"## mask {m}, σ 2, k 10", "", "| image | set | M share | cfg3 | d | c | d − cfg3 | c − cfg3 | d − c |", "|---|---|---|---|---|---|---|---|---|"]
        for s in S["val"]:
            r = j["images"][s]
            b = r["beta"][f"{m}|s2|k10"]
            pl.append(f"| {s}{' (084)' if s == BAD else ''} | {'42' if s in S['the42'] else '38'} | {r['M_share'][f'{m}|k10']:.3f} | "
                      + " | ".join(f3(b[a]) for a in ("cfg3", "d", "c")) + " | "
                      + " | ".join(f3(v, True) for v in (b["d"] - b["cfg3"], b["c"] - b["cfg3"], b["d"] - b["c"])) + " |")
        pl.append("")
    pl += ["## M share of valid pixels, every mask × k", "", "| image | " + " | ".join(f"{m} k{k}" for m in MASKS for k in KS) + " |",
           "|---|" + "---|" * (len(MASKS) * len(KS))]
    for s in S["val"]:
        r = j["images"][s]
        pl.append(f"| {s} | " + " | ".join(f"{r['M_share'][f'{m}|k{k}']:.3f}" for m in MASKS for k in KS) + " |")
    pl += ["", "## Sanity images (d < c < configuration 3 by eye), every setting", ""]
    for s in ("adke_neel_083", "baskar_akilan_004"):
        r = j["images"][s]
        pl += [f"### {s}", "", "| setting | cfg3 | d | c | order d < c < cfg3 |", "|---|---|---|---|---|"]
        n_ok = 0
        for key in settings:
            b = r["beta"][key]
            ok = b["d"] < b["c"] < b["cfg3"]
            n_ok += ok
            pl.append(f"| {key.replace('|', ' ')} | {f3(b['cfg3'])} | {f3(b['d'])} | {f3(b['c'])} | {'yes' if ok else 'no'} |")
        pl += ["", f"Order holds in {n_ok} of {len(settings)} settings.", ""]
    (D / "per_image.md").write_text("\n".join(pl))
    print("report written")


# ------------------------------------------------------------------------------------------------ figures
def tone(x, p):
    return (np.clip(x / p, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)


def label(im, text, scale=0.6):
    im = im.copy()
    cv2.rectangle(im, (0, 0), (im.shape[1], 26), (255, 255, 255), -1)
    cv2.putText(im, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), 1, cv2.LINE_AA)
    return im


def figures():
    P = Part("texture_share_fig", "Texture share: M pictures and L crops (val)")
    res = load_res(P)
    D.mkdir(parents=True, exist_ok=True)
    # M pictures at k = 5: coarse sc4 t90 and raw step; outside M dimmed and tinted, edge set in red
    for stem in ("adke_neel_083", "baskar_akilan_004", "amir_adnan_023"):
        img, I = load_image(stem)
        lI = np.log(np.maximum(I.astype(np.float64), 1.0))
        valid, base, edges, Ms = masks_for(I, lI, stem)
        rgb = tone(I.astype(np.float64), np.percentile(I, 99.5))
        tiles = [label(rgb, f"{stem} input")]
        for m in ("coarse_sc4_t90", "raw_step"):
            M = Ms[(m, 5)]
            t = rgb.astype(np.float64)
            t[~M] = 0.25 * t[~M] + 0.75 * np.array([40, 60, 140])
            t[edges[m]] = (230, 40, 40)
            tiles.append(label(t.astype(np.uint8), f"M, {m}, k 5 (dark blue = outside M, red = E), M share {M.sum() / valid.sum():.2f}"))
        comp = np.concatenate([np.concatenate([x, np.full((x.shape[0], 8, 3), 255, np.uint8)], 1) for x in tiles], 1)
        cv2.imwrite(str(D / f"M_k5_{stem}.png"), cv2.cvtColor(comp, cv2.COLOR_RGB2BGR))
        print("M picture", stem, flush=True)

    # L crops: full resolution (1:1 pixels), the 320 x 320 window with the largest HP(lI)^2 energy inside the primary M
    # (coarse sc4 t90, sigma 2, k 10); one display divisor per image = 99.5th percentile of pooled exp(log L), 3 arms
    rows, info = [], {}
    CW = 320
    for stem in ("adke_neel_074", "acharya_mrudula_039", "adke_neel_083", "baskar_akilan_004"):
        img, I = load_image(stem)
        lI = np.log(np.maximum(I.astype(np.float64), 1.0))
        valid, base, edges, Ms = masks_for(I, lI, stem)
        en = (hp(lI, 2) ** 2).sum(-1) * Ms[PRIMARY[0], PRIMARY[2]]
        box = ndi.uniform_filter(en, CW, mode="constant")
        H, W = en.shape
        h0 = CW // 2
        sub = box[h0:H - CW + h0 + 1, h0:W - CW + h0 + 1]
        y, x = np.unravel_index(np.argmax(sub), sub.shape)
        Ls = {}
        for k_, run, bundle in ARMS:
            f, _ = solve_path(res, run, bundle, stem)
            P.src(f, "Stage 6 solve (read-only)")
            Ls[k_] = np.exp(np.load(f)["log_L"].astype(np.float64))
        pL = np.percentile(np.concatenate([Ls[k].ravel() for k in Ls]), 99.5)
        sl = (slice(y, y + CW), slice(x, x + CW))
        tiles = [label(tone(I.astype(np.float64), np.percentile(I, 99.5))[sl], f"{stem} input", 0.45)]
        for k_ in ("cfg3", "d", "c"):
            tiles.append(label(tone(Ls[k_], pL)[sl], f"L, {ARM_NAME[k_]}", 0.45))
        info[stem] = dict(x0=int(x), y0=int(y), size=CW, L_divisor=float(pL))
        rows.append(np.concatenate([np.concatenate([t, np.full((CW, 6, 3), 255, np.uint8)], 1) for t in tiles], 1))
        print("crop", stem, x, y, flush=True)
    comp = np.concatenate([np.concatenate([r, np.full((6, r.shape[1], 3), 255, np.uint8)], 0) for r in rows], 0)
    cv2.imwrite(str(D / "L_crops_4img.png"), cv2.cvtColor(comp, cv2.COLOR_RGB2BGR))
    (D / "L_crops_4img.json").write_text(json.dumps(dict(rule="320x320 window at full resolution with the largest sum of HP(log I)^2 (sigma 2) "
                                                         "inside M (coarse sc4 t90, k 10); L divisor = 99.5th pct of pooled exp(log L) over the 3 arms; "
                                                         "gamma 1/2.2; columns input, configuration 3, d, c", crops=info), indent=1))
    P.write()


if __name__ == "__main__":
    {"compute": compute, "report": report, "figures": figures}[sys.argv[1]]()
