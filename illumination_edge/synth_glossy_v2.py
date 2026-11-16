#!/usr/bin/env python3
"""Synthetic glossy v2 (NEXT_PLAN.md section 1): build from the frozen spec only.

    illumination_edge/run.sh synth_glossy_v2.py build [--workers 6]   # -> outputs/synth_glossy_v2/<case>/{images,step,material}/ + manifest.csv

Every parameter comes from walkthrough/study2/synth_glossy_v2_spec.json; the builder refuses if its SHA-256 differs
from the frozen value (DECISIONS.md 2026-11-15). Cases G1-G7 as the spec; step = ../edges step detector (defaults),
material = material_edges.detect (frozen detector), both on the synthetic image with the base ISD.
"""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import common as C

HERE = Path(__file__).resolve().parent
SPEC = HERE / "walkthrough" / "study2" / "synth_glossy_v2_spec.json"
SPEC_SHA = "c6e05f3973cfc1d428ac6efaa7111cb8323689a9690c6440933823488825d074"
OUT = C.OUT / "synth_glossy_v2"


def spec():
    if hashlib.sha256(SPEC.read_bytes()).hexdigest() != SPEC_SHA:
        raise SystemExit("synth_glossy_v2_spec.json differs from the frozen spec")
    return json.loads(SPEC.read_text())


def bases_v2():
    with open(C.OUT / "benchmark_v2" / "manifest.csv") as f:
        return [r for r in csv.DictReader(f) if r["set"] == "base"]


def L_env(img, sky):
    I = img.astype(np.float64)
    ok = np.all((I > 0) & (I < 65000), -1) & ~sky
    return float(np.percentile(I[ok].mean(-1), 99.5))


def texture(rng, j, shape_bbox, blur, bases):
    """A crop of base j (linear), scaled, flipped, blurred; returns (h, w, 3) float, region normalisation later."""
    src = C.load_rgb(C.OUT / "benchmark_v2" / "images" / f"{bases[j]['id']}.tif").astype(np.float32)
    sc = float(rng.uniform(0.5, 1.5))
    src = cv2.resize(src, None, fx=sc, fy=sc, interpolation=cv2.INTER_LINEAR)
    src = src[:, ::-1]
    h, w = shape_bbox
    if src.shape[0] < h or src.shape[1] < w:
        src = cv2.resize(src, (max(w, src.shape[1]), max(h, src.shape[0])), interpolation=cv2.INTER_LINEAR)
    r0 = int(rng.integers(0, src.shape[0] - h + 1))
    c0 = int(rng.integers(0, src.shape[1] - w + 1))
    T = np.ascontiguousarray(src[r0:r0 + h, c0:c0 + w])
    if blur > 0:
        T = cv2.GaussianBlur(T, (0, 0), blur)
    return T.astype(np.float64)


def add_noise(rng, o, m, S, gains):
    for c in range(3):
        Sc = S[..., c] if np.ndim(S) else S
        o[..., c][m] += Sc + rng.normal(0, 1, int(m.sum())) * np.sqrt(np.maximum(gains[c] * Sc, 0))


def _one(job):
    cv2.setNumThreads(1)
    import major_edges as MJ
    import make_benchmark as MB
    case, i, P = job
    rng = np.random.default_rng([0, i, P["tag"]])
    if P["base"] == "v2":
        bases = bases_v2()
        r = bases[i % len(bases)]
        img = C.load_rgb(C.OUT / "benchmark_v2" / "images" / f"{r['id']}.tif").astype(np.float64)
        gt = np.load(C.OUT / "benchmark_v2" / r["gt"])
        H, W = img.shape[:2]
        w, sky = C.load_geom(r["stem"], (H, W))
        sky = np.zeros((H, W), bool) if sky is None else sky.astype(bool)
        regions = MB.geom_regions(w)
        cl = gt["centerline"].astype(bool)
        ids, cnt = np.unique(regions[cl & (regions > 0)], return_counts=True)
        order = ids[np.argsort(-cnt)]
        chosen = [int(x) for x in order[:2] if cnt[list(ids).index(x)] >= 0.1 * cl.sum()] or ([int(order[0])] if len(order) else [])
        gains = [float(g) for g, _ in gt["noise"]]
        isd, stem, base_id, gtp, wbase = r["isd"], r["stem"], r["id"], str(C.OUT / "benchmark_v2" / r["gt"]), r["w"]
    else:
        items = MJ.set_items("lightness")
        name, p, isd_p, _, _, ex = items[i % len(items)]
        img = C.load_rgb(p).astype(np.float64)
        H, W = img.shape[:2]
        gtl = np.load(ex["gt"])
        lab = gtl["label"]
        w, sky = C.load_geom(ex["stem"], (H, W))
        sky = np.zeros((H, W), bool) if sky is None else sky.astype(bool)
        regions = MB.geom_regions(w)
        chosen = sorted({int(np.bincount(regions[lab == k].ravel()).argmax()) for k in np.unique(lab[lab > 0])})
        gains = [float(max(g, 0)) for g, _ in C.ME.estimate_noise(img.astype(np.uint16))]
        isd, stem, base_id, gtp, wbase, cl = str(isd_p), ex["stem"], name, ex["gt"], "", None
    Le = L_env(img, sky)
    o = img.copy()
    draws = {}
    isd_u = cv2.imread(str(isd), cv2.IMREAD_UNCHANGED).astype(np.float64)
    isd_u /= np.maximum(np.linalg.norm(isd_u, axis=-1, keepdims=True), 1e-12)
    bases = bases_v2()
    band_all = np.zeros((H, W), bool)
    for k in chosen:
        m = regions == k
        rr, cc = np.nonzero(m)
        bb = (rr.min(), rr.max() + 1, cc.min(), cc.max() + 1)
        d = {}
        if case in ("G1", "G7"):
            F = float(rng.uniform(*P["F"]))
            add_noise(rng, o, m, F * Le, gains)
            d = dict(F=F)
        elif case == "G2":
            F = float(rng.uniform(*P["F"]))
            u = isd_u[m].mean(0)
            u /= np.linalg.norm(u)
            b = np.array(P["sky_log_rgb"], float)
            b = b - (b @ u) * u
            b /= np.linalg.norm(b)
            phi = np.radians(float(rng.uniform(*P["phi_deg"])))
            b = b * np.cos(phi) + np.cross(u, b) * np.sin(phi) + u * (u @ b) * (1 - np.cos(phi))
            sig = float(rng.uniform(*P["sigma"]))
            c = np.exp(sig * b)
            c /= c.mean()
            Sv = F * Le * c
            for ch in range(3):
                o[..., ch][m] += Sv[ch] + rng.normal(0, 1, int(m.sum())) * np.sqrt(gains[ch] * Sv[ch])
            d = dict(F=F, sigma=sig, phi_deg=float(np.degrees(phi)), c=c.round(4).tolist())
        elif case in ("G3", "G5", "G6"):
            j = int((i + 1 + rng.integers(0, 59)) % 60)
            blur = float(rng.uniform(*P["blur_sigma"]))
            T = texture(rng, j, (bb[1] - bb[0], bb[3] - bb[2]), blur, bases)
            Tm = T[rr - bb[0], cc - bb[2]]
            Tm /= max(Tm.mean(), 1e-9)
            if case == "G3":
                F = float(rng.uniform(*P["F"]))
                S = F * Le * Tm
                for ch in range(3):
                    o[..., ch][rr, cc] += S[:, ch] + rng.normal(0, 1, len(rr)) * np.sqrt(gains[ch] * S[:, ch])
                d = dict(F=F, texture_base=j, blur=blur)
            elif case == "G5":
                R = float(rng.uniform(*P["R"]))
                dd = float(rng.uniform(*P["residual_diffuse"]))
                S = R * Le * Tm
                for ch in range(3):
                    o[..., ch][rr, cc] = S[:, ch] + dd * img[..., ch][rr, cc] + rng.normal(0, 1, len(rr)) * np.sqrt(gains[ch] * S[:, ch])
                d = dict(R=R, residual_diffuse=dd, texture_base=j, blur=blur)
            else:
                F = float(rng.uniform(*P["F"]))
                S = F * Le * Tm
                if i < P["clear_first"]:
                    j2 = int((i + 1 + rng.integers(0, 59)) % 60)
                    Bg = texture(rng, j2, (bb[1] - bb[0], bb[3] - bb[2]), 0.0, bases)[rr - bb[0], cc - bb[2]]
                    Bg *= img[rr, cc].mean() / max(Bg.mean(), 1e-9)
                    for ch in range(3):
                        o[..., ch][rr, cc] = (1 - F) * Bg[:, ch] + S[:, ch] + rng.normal(0, 1, len(rr)) * np.sqrt(gains[ch] * S[:, ch])
                    d = dict(F=F, kind="clear", texture_base=j, background_base=j2, blur=blur)
                else:
                    for ch in range(3):
                        o[..., ch][rr, cc] += S[:, ch] + rng.normal(0, 1, len(rr)) * np.sqrt(gains[ch] * S[:, ch])
                    d = dict(F=F, kind="backing", texture_base=j, blur=blur)
        elif case == "G4":
            F = float(rng.uniform(*P["F"]))
            far = (C.dist_to(cl) > P["centreline_clearance_px"])[rr, cc] if cl is not None else np.ones(len(rr), bool)
            pool = np.flatnonzero(far) if far.any() else np.arange(len(rr))
            p0 = int(pool[rng.integers(0, len(pool))])
            th = float(rng.uniform(0, np.pi))
            wd = float(rng.uniform(*P["band_width_px"]))
            nvec = np.array([-np.sin(th), np.cos(th)])
            dist = np.abs((rr - rr[p0]) * nvec[0] + (cc - cc[p0]) * nvec[1])
            band = dist <= wd / 2
            kind = "dark_neutral" if rng.uniform() < P["materials"]["dark_neutral"]["p"] else "red_lens"
            Mt = P["materials"][kind]
            a2 = float(rng.uniform(*Mt["albedo"]))
            col = np.array(Mt["colour"], float)
            col /= col.mean()
            br, bc = rr[band], cc[band]
            lum = img[br, bc].mean(-1)
            for ch in range(3):
                o[..., ch][br, bc] = (a2 / P["paint_albedo_nominal"]) * lum * col[ch]
            paint = np.zeros((H, W), bool)
            paint[rr[~band], cc[~band]] = True
            add_noise(rng, o, paint, F * Le, gains)
            d = dict(F=F, band_kind=kind, albedo=a2, width=wd, angle=th, point=[int(rr[p0]), int(cc[p0])], band_px=int(band.sum()))
            band_all[br, bc] = True
        draws[str(k)] = d
    nm = f"{case}_{i:03d}"
    if case == "G4" and chosen:
        np.savez_compressed(OUT / case / "aux" / f"{nm}_band.npz", band=band_all)   # union over the chosen regions (fixed 2026-11-15)
    if job_replay_check(case, nm, o):
        return dict(id=nm, replay_ok=True)
    C.save_rgb(OUT / case / "images" / f"{nm}.tif", np.clip(np.rint(o), 0, 65535).astype(np.uint16))
    rm = np.isin(regions, chosen)
    np.savez_compressed(OUT / case / "aux" / f"{nm}_regions.npz", glossy=rm)
    return dict(id=nm, case=case, i=i, base=base_id, stem=stem, isd=isd, gt=gtp, w=wbase, L_env_base=round(Le, 2), regions=json.dumps(chosen),
                draws=json.dumps(draws))


REPLAY = {"on": False}


def job_replay_check(case, nm, o):
    """In replay mode: compare the regenerated image with the saved one (must be identical) instead of writing it."""
    if not REPLAY["on"]:
        return False
    saved = C.load_rgb(OUT / case / "images" / f"{nm}.tif")
    if not np.array_equal(saved, np.clip(np.rint(o), 0, 65535).astype(np.uint16)):
        raise SystemExit(f"{nm}: replayed image differs from the built image")
    return True


def _replay(job):
    REPLAY["on"] = True
    return _one(job)


def cmd_bands(a):
    """Replay G4 from the frozen spec to rewrite the band masks as the union over regions (the build saved only the last
    region's band); every replayed image is checked to equal the built image."""
    import multiprocessing
    S = spec()
    P = S["cases"]["G4"]
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_replay, [("G4", i, P) for i in range(P["size"])]))
    print("G4 replayed:", len(res), "images, all identical to the build")


def _material(job):
    cv2.setNumThreads(1)
    p, isd, out = job
    if Path(out).exists():
        return
    img = C.load_rgb(p)
    np.savez_compressed(out, edges=C.ME.detect(img, cv2.imread(str(isd), cv2.IMREAD_UNCHANGED))["edges"].astype(bool))


def cmd_build(a):
    import multiprocessing
    import baseline_ref as BR
    S = spec()
    for case, P in S["cases"].items():
        for sub in ("images", "step", "material", "aux"):
            (OUT / case / sub).mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            rows = list(ex.map(_one, [(case, i, P) for i in range(P["size"])]))
        with open(OUT / case / "manifest.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        BR.step_batch(OUT / case / "images", OUT / case / "step", a.workers)
        with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            list(ex.map(_material, [(str(OUT / case / "images" / f"{r['id']}.tif"), r["isd"], str(OUT / case / "material" / f"{r['id']}.npz")) for r in rows]))
        print(case, len(rows), "images", flush=True)
    (OUT / "spec_sha256.txt").write_text(SPEC_SHA + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build").add_argument("--workers", type=int, default=6)
    sub.add_parser("bands").add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    {"build": cmd_build, "bands": cmd_bands}[a.cmd](a)


if __name__ == "__main__":
    main()
