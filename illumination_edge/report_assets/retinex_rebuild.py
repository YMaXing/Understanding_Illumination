"""Retinex baseline row (registered in report-assets 5507635, before computing): rebuild classic and colour Retinex on the
80 train + val images with saved maps. Grader (metrics) env:

    env -u PYTHONPATH ../../../codebase/metrics/.venv/bin/python retinex_rebuild.py maps [--workers 2]
    env -u PYTHONPATH ../../../codebase/metrics/.venv/bin/python retinex_rebuild.py pairs

The Phase 7 code is used unchanged (metrics/core/retinex.classic_retinex, metrics-v1 65f8c5c; training/training/retinex.
colour_retinex, 450678f), imported read-only from ../codebase-pipeline (whose metrics/ links the canonical checkout). The
only change: core.retinex's DCT backend (scipy.fft.dctn / idctn, orthonormal type 2) is replaced by a numpy-only FFT
implementation, so no scipy call touches image data; it is checked against scipy on synthetic arrays first.
ℓI is the grader's own (Grader(split, images, keep_log_I=True).log_I), as tools/grade_refs.py used it.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import argparse
import json
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

PROJECT = PP.root("project")
PIPE = PP.REPO
OUTR = PP.root("report_assets") / "retinex"
RUNS = OUTR / "runs"
CLASSIC = [0.0025, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16]
COLOUR = [(ty, tr) for ty in (0.025, 0.05, 0.1, 0.2) for tr in (0.0025, 0.005, 0.01, 0.02)]
ROWS = [(f"retinex_classic_t{t:g}", "classic", t) for t in CLASSIC] + [(f"retinex_colour_y{ty:g}_r{tr:g}", "colour", (ty, tr)) for ty, tr in COLOUR]
TRIVIAL = [("trivial_all_R", "allR", None), ("trivial_all_L", "allL", None)]   # amendment 1 (be28ee1): "the two cheats"


# ---------------------------------------------------------------- numpy orthonormal DCT-II / III (Makhoul, via FFT)
def _dct2_1d(x, axis):
    x = np.moveaxis(np.asarray(x, np.float64), axis, -1)
    N = x.shape[-1]
    v = np.concatenate([x[..., ::2], x[..., 1::2][..., ::-1]], axis=-1)
    V = np.fft.fft(v, axis=-1)
    k = np.arange(N)
    y = 2.0 * np.real(V * np.exp(-1j * np.pi * k / (2 * N)))
    y[..., 0] *= np.sqrt(1.0 / (4 * N))
    y[..., 1:] *= np.sqrt(1.0 / (2 * N))
    return np.moveaxis(y, -1, axis)


def _idct2_1d(X, axis):
    X = np.moveaxis(np.asarray(X, np.float64), axis, -1)
    N = X.shape[-1]
    Y = X.copy()
    Y[..., 0] *= np.sqrt(4.0 * N)
    Y[..., 1:] *= np.sqrt(2.0 * N)
    k = np.arange(N)
    Yr = np.concatenate([np.zeros(Y.shape[:-1] + (1,)), Y[..., :0:-1]], axis=-1)  # Y_{N-k}, with Y_N = 0
    V = 0.5 * np.exp(1j * np.pi * k / (2 * N)) * (Y - 1j * Yr)
    v = np.real(np.fft.ifft(V, axis=-1))
    x = np.empty_like(v)
    h = (N + 1) // 2
    x[..., ::2] = v[..., :h]
    x[..., 1::2] = v[..., h:][..., ::-1]
    return np.moveaxis(x, -1, axis)


def dctn(a, type=2, norm="ortho"):
    assert type == 2 and norm == "ortho"
    for ax in range(np.ndim(a)):
        a = _dct2_1d(a, ax)
    return a


def idctn(a, type=2, norm="ortho"):
    assert type == 2 and norm == "ortho"
    for ax in range(np.ndim(a)):
        a = _idct2_1d(a, ax)
    return a


def dct_check():
    from scipy import fft as sfft
    rng = np.random.default_rng(0)
    out = {}
    for shp in ((768, 1023), (7, 5), (1, 9), (6, 4)):
        a = rng.standard_normal(shp)
        d1 = float(np.max(np.abs(dctn(a) - sfft.dctn(a, type=2, norm="ortho"))))
        d2 = float(np.max(np.abs(idctn(a) - sfft.idctn(a, type=2, norm="ortho"))))
        out[f"{shp[0]}x{shp[1]}"] = dict(dct=d1, idct=d2)
    ok = all(max(v.values()) <= 1e-10 for v in out.values())
    return out, ok


def modules():
    for p in (PIPE / "training", PIPE / "training" / "tools", PIPE / "metrics"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from training import common as CM
    from training import retinex as RX
    import phase7l as P7
    import core.retinex as CR
    CR.fft = types.SimpleNamespace(dctn=dctn, idctn=idctn)  # numpy backend; the Phase 7 functions are unchanged
    return CM, RX, P7, CR


def split_stems():
    CM, RX, P7, CR = modules()
    sets = json.loads((PIPE / "edge_pipeline" / "configs" / "pipeline_study" / "imagesets.json").read_text())["sets"]
    st = CM.split_table()
    s80 = sets["all80"]
    return {sp: [s for s in s80 if st[s]["split"] == sp] for sp in ("train", "val")}, sets


def work(args):
    split, stems, rows = args
    CM, RX, P7, CR = modules()
    G = P7.grader(split, [0.10, 0.30], images=stems)
    tm = {}
    for s in G.stems:
        lI = np.asarray(G.log_I[s], np.float64)
        for rid, fam, par in rows:
            f = RUNS / rid / s / f"{s}_optimum.npz"
            if f.exists():
                continue
            t0 = time.time()
            if fam == "classic":
                lR = CR.classic_retinex(lI, par, "channel_norm")
            elif fam == "colour":
                lR = RX.colour_retinex(lI, *par)
            elif fam == "allR":
                lR = lI.copy()
            else:
                lR = np.zeros_like(lI)
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, log_R=lR.astype(np.float32), log_L=(lI - lR).astype(np.float32))
            tmp.rename(f)
            tm.setdefault(rid, []).append(time.time() - t0)
    return {k: float(np.median(v)) for k, v in tm.items()}


def cmd_trivial():
    sp, _ = split_stems()
    for spl in ("train", "val"):
        work((spl, sp[spl], TRIVIAL))
    print("trivial rows done")


def cmd_maps(workers):
    chk, ok = dct_check()
    (OUTR).mkdir(parents=True, exist_ok=True)
    (OUTR / "dct_check.json").write_text(json.dumps(dict(check=chk, ok=ok), indent=1))
    if not ok:
        raise SystemExit(f"numpy DCT differs from scipy: {chk}")
    sp, sets = split_stems()
    # configuration-3 reference: Part M's 20,000-cap batch solves (phase7m/M/batch_cfg3), npz only (read-only links).
    # Deviation from the registration, recorded in the results entry: the registered e2e_cfg3 folders hold 40,000-cap
    # solves, and no 20k solve on all 80 carries the pipeline-study bundle hash (its bundles add a meta block). batch_cfg3
    # matches Stage 1's a_cfg3 runs within Part M's parity tolerance (max |d log R| <= 8e-4 < 1e-3, 15 images).
    ref = RUNS / "a_cfg3.g_none.r_frozen"
    for s in sets["all80"]:
        d = ref / s
        d.mkdir(parents=True, exist_ok=True)
        f = d / f"{s}_optimum.npz"
        if not f.exists():
            f.symlink_to(PP.legacy("codebase") / "training" / "outputs" / "phase7m" / "M" / "batch_cfg3" / s / f"{s}_optimum.npz")
    half = [ROWS[0::2], ROWS[1::2]]
    jobs = [(spl, sp[spl], rows) for spl in ("train", "val") for rows in half]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        tms = list(ex.map(work, jobs))
    (OUTR / "timing.json").write_text(json.dumps(dict(wall_min=(time.time() - t0) / 60, median_s_per_image=tms), indent=1))
    print("maps done", (time.time() - t0) / 60, "min")


def cmd_pairs():
    """Detector variant inputs: per pair, |dlY| and |d rho| at the band's edge link (largest |dlY| link with both pixels in
    the pair's segment band), from the grader's lI. Threshold-free; the score uses the selected T_Y, T_rho later."""
    CM, RX, P7, CR = modules()
    seg = np.load(PP.root("report_assets") / "sources" / "pair_segments.npz")
    meta = json.loads((PP.legacy("codebase-sobel") / "illumination_edge" / "outputs" / "continuous_screen" / "pair_meta.json").read_text())
    sp, _ = split_stems()
    dY = np.full(len(meta), np.nan)
    dR = np.full(len(meta), np.nan)
    order = np.argsort(seg["i"], kind="stable")
    I_, R_, C_ = seg["i"][order], seg["r"][order], seg["c"][order]
    starts = np.searchsorted(I_, np.arange(len(meta)))
    ends = np.searchsorted(I_, np.arange(len(meta)), side="right")
    by_img = {}
    for k, m in enumerate(meta):
        by_img.setdefault(m["image"], []).append(k)
    for spl, stems in sp.items():
        G = P7.grader(spl, [0.10, 0.30], images=stems)
        for s in G.stems:
            I = np.exp(np.asarray(G.log_I[s], np.float64))   # as colour_retinex
            lY = np.log(np.maximum(I.mean(-1), 1e-12))
            rho = I / np.maximum(I.sum(-1, keepdims=True), 1e-12)
            for k in by_img[s]:
                rr, cc = R_[starts[k]:ends[k]], C_[starts[k]:ends[k]]
                S = set(zip(rr.tolist(), cc.tolist()))
                best = (-1.0, np.nan)
                for r, c in S:
                    for r2, c2 in ((r, c + 1), (r + 1, c)):
                        if (r2, c2) in S:
                            g = abs(lY[r2, c2] - lY[r, c])
                            if g > best[0]:
                                best = (g, float(np.linalg.norm(rho[r2, c2] - rho[r, c])))
                dY[k], dR[k] = best
        del G
    np.savez(OUTR / "pair_edge_links.npz", dY=dY, drho=dR)
    print("pairs done; NaN", int(np.isnan(dY).sum()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("maps", "pairs", "check", "trivial"))
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if a.cmd == "check":
        print(dct_check())
    elif a.cmd == "trivial":
        cmd_trivial()
    elif a.cmd == "maps":
        cmd_maps(min(a.workers, 2))
    else:
        cmd_pairs()
