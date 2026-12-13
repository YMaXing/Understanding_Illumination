#!/usr/bin/env python3
"""Three-layer prototype I = R·L + S (training/training/three_layer.py; DECISIONS.md "Three-layer prototype"). Train
images only; nothing is written under <Project>/pipeline_study/ (it is only read: arm d's bundles and manifest).

    training/run_cpu.sh tools/three_layer.py noise                       # noise level of the 13 glossy train images (λ_S grid)
    training/run_cpu.sh tools/three_layer.py masks --setting automatic   # DMS46 component maps
    training/run_cpu.sh tools/three_layer.py masks --setting user        # the owner's surface masks (gated, see below)
    training/run.sh     tools/three_layer.py run --round1 A|B --setting automatic|user [--stems ...]   # GPU

Mask settings (amendment 1):
  automatic       DMS46 {Glass, Metal, Mirror} (phase8j/ext/dms46/<stem>.npz "label"), per class 8-connected components
                  ≥ 200 px, grown 2 px.
  user            "user-assisted": the owner's glossy-surface masks (reflection-sizing, training/tools/surface_picker;
                  outputs/surface_picker/selections/<stem>.json + masks/<stem>.png). Gate: the picker's manifest.json
                  SHA-256 must appear in reflection-sizing's committed DECISIONS.md, and the manifest's SHA-256 of each
                  image's selection and PNG must match the files. Each mask is rebuilt from its selected segment ids
                  and the SAM 2.1 map (phase8i/sam/masks/<stem>.npz) and must equal the PNG; components = one per
                  selected segment (its 8-connected parts ≥ 200 px), grown 2 px, as the automatic rule.
Run: arm d's inputs exactly as pipeline_study.solve_image reads them (d_soft_conf.g_none.r_frozen, all80 manifest and
flag, bundle_reader with content and env hash; the canonical image through the grader's loader); arm d's solver
settings (λ_m 1, q 0.95, δ 1e-4, η 1e-6, s 0.25, tol PD.TOL, cap 20,000 per round); K 4, stop at < 1 % S change.
λ_S grid: k · σ̂ with k ∈ {1, 2, 4} (k = 2 primary), σ̂ = the image's noise level (sigma_hat: median over channels of
TL.noise_sigma on the pixels with 1 < I < 65000 in every channel). Round 1 is solved once per image and setting and
shared by the λ_S values. Outputs:
Amendment 2: round-1 option --round1 A (masked pixels out of round 1's material term) or B (× 10 smoothness inside M
on unrelaxed links in round 1); the groups' body anchor is the median of their small-S pixels (S step, and material
term from round 2 on).
  outputs/three_layer/runs/<round1>/<setting>/round1/<stem>/          (S = 0 and the round-1 option, mask groups only)
  outputs/three_layer/runs/<round1>/<setting>/k<k>/<stem>/             <stem>_three_layer.npz, <stem>_R/L/S.tiff, <stem>_three_layer.json
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import common as CM  # noqa: E402
from training import three_layer as TL  # noqa: E402

PROJ = CM.CODEBASE.parent
OUT = CM.OUT / "three_layer"
DMS = PROJ / "codebase-prep-8a" / "edge_pipeline" / "outputs" / "phase8j" / "ext" / "dms46"
SAM = PROJ / "codebase-prep-8a" / "edge_pipeline" / "outputs" / "phase8i" / "sam" / "masks"
REFL = PROJ / "codebase-reflection"
PICK = REFL / "training" / "outputs" / "surface_picker"
REFL_BRANCH = "reflection-sizing"
ARM_D = "d_soft_conf.g_none.r_frozen"
SETTINGS = ("automatic", "user")
SETTING_NAME = {"automatic": "automatic (DMS46)", "user": "user-assisted"}
K_SIGMA = (1.0, 2.0, 4.0)         # λ_S = k · σ̂ (the image's noise level); k = 2 primary (DECISIONS.md, three-layer registration)
K_PRIMARY = 2.0
CAP, K = 20000, TL.K_ROUNDS


def sha_arr(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def glossy13():
    st = CM.split_table()
    return sorted(s for s, r in st.items() if r["split"] == "train" and r.get("glossy_pool"))


def check_stems(stems):
    g = set(glossy13())
    for s in stems:
        CM.assert_allowed(s)
        if s not in g:
            raise SystemExit(f"{s}: not one of the 13 glossy train images (tonight's scope)")


def load_rgb_I(stem):
    K_, IO, cfg = CM.grader_modules()
    img = CM.ROOT / "outputs" / "phase7m" / "M" / "e2e_cfg3" / stem / "images" / f"{stem}.tif"
    return IO.load_image(cfg, stem, path=img)["lI"], img


# ---------------------------------------------------------------- noise
def cmd_noise(a):
    rows = {}
    for s in glossy13():
        lI, img = load_rgb_I(s)
        I = np.exp(lI)
        with np.load(DMS / f"{s}.npz") as z:
            comp = TL.label_components(z["label"])
        M = comp > 0
        valid = np.all((I > 1) & (I < 65000), -1)
        rows[s] = dict(sigma_all=TL.noise_sigma(I, valid).tolist(), sigma_mask=TL.noise_sigma(I, valid & M).tolist() if (valid & M).any() else None,
                       I_median_all=np.median(I[valid], 0).tolist(), I_median_mask=np.median(I[valid & M], 0).tolist() if (valid & M).any() else None,
                       mask_share=float(M.mean()), image=str(img), image_sha256=CM.sha256(img))
        print(s, np.round(rows[s]["sigma_all"], 2), None if rows[s]["sigma_mask"] is None else np.round(rows[s]["sigma_mask"], 2),
              np.round(rows[s]["I_median_all"], 0), f"mask {100 * M.mean():.1f}%", flush=True)
    sa = np.array([r["sigma_all"] for r in rows.values()])
    sm = np.array([r["sigma_mask"] for r in rows.values() if r["sigma_mask"] is not None])
    summ = dict(sigma_all_median_per_channel=np.median(sa, 0).tolist(), sigma_all_median=float(np.median(sa)),
                sigma_all_p90=float(np.percentile(sa, 90)), sigma_mask_median=float(np.median(sm)), sigma_mask_p90=float(np.percentile(sm, 90)))
    print(json.dumps(summ, indent=1))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "noise.json").write_text(json.dumps(dict(rows=rows, summary=summ, method="TL.noise_sigma (Immerkær kernel, MAD), valid = 1 < I < 65000 in all channels"), indent=1))


# ---------------------------------------------------------------- masks
def committed_in_reflection(sha):
    txt = subprocess.run(["git", "-C", str(REFL), "show", f"{REFL_BRANCH}:illumination_edge/DECISIONS.md"], capture_output=True, text=True).stdout
    return sha in txt


def manifest_shas(obj, acc=None):
    """Every (string → 64-hex string) association in a JSON tree, keyed by the nearest path-like string."""
    acc = {} if acc is None else acc
    if isinstance(obj, dict):
        path = next((v for k, v in obj.items() if isinstance(v, str) and ("/" in v or v.endswith((".png", ".json")))), None)
        for k, v in obj.items():
            if isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v):
                if path is not None and k in ("sha256", "sha", "hash"):
                    acc[path] = v
                elif "/" in k or k.endswith((".png", ".json")):
                    acc[k] = v
            else:
                manifest_shas(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            manifest_shas(v, acc)
    return acc


def user_components(stem, man_shas):
    sel_p, png_p = PICK / "selections" / f"{stem}.json", PICK / "masks" / f"{stem}.png"
    for p in (sel_p, png_p):
        want = next((v for k, v in man_shas.items() if k.endswith(f"{p.parent.name}/{p.name}")), None)
        if want is None:
            raise SystemExit(f"{p}: not listed in the picker manifest (stop; report)")
        if CM.sha256(p) != want:
            raise SystemExit(f"{p}: SHA-256 differs from the picker manifest (stop; report)")
    sel = json.loads(sel_p.read_text())
    if not sel.get("done"):
        raise SystemExit(f"{sel_p}: not marked done")
    import cv2
    png = cv2.imread(str(png_p), cv2.IMREAD_UNCHANGED)
    with np.load(SAM / f"{stem}.npz") as z:
        sam = z["label"]
    ids = [int(i) for i in sel["ids"]]
    rebuilt = np.isin(sam, ids)
    if png.shape != sam.shape or not np.array_equal(rebuilt, png > 0):
        raise SystemExit(f"{stem}: the mask rebuilt from the selection and the SAM map differs from the PNG (stop; report)")
    comp = TL.label_components(sam, classes=tuple(ids))
    src = dict(selection=str(sel_p), selection_sha256=CM.sha256(sel_p), png=str(png_p), png_sha256=CM.sha256(png_p),
               sam=str(SAM / f"{stem}.npz"), sam_sha256=CM.sha256(SAM / f"{stem}.npz"), ids=ids)
    return comp, src


def cmd_masks(a):
    stems = a.stems or glossy13()
    check_stems(stems)
    d = OUT / "masks" / a.setting
    d.mkdir(parents=True, exist_ok=True)
    man_shas = None
    gate = None
    if a.setting == "user":
        mp = PICK / "manifest.json"
        if not mp.exists():
            raise SystemExit(f"{mp}: the owner's masks are not finished (no manifest)")
        msha = CM.sha256(mp)
        if not committed_in_reflection(msha):
            raise SystemExit(f"{mp}: SHA-256 {msha} is not in {REFL_BRANCH}'s committed DECISIONS.md")
        man_shas = manifest_shas(json.loads(mp.read_text()))
        gate = dict(manifest=str(mp), manifest_sha256=msha, committed_in=f"{REFL_BRANCH}:illumination_edge/DECISIONS.md")
    files = {}
    for s in stems:
        if a.setting == "automatic":
            with np.load(DMS / f"{s}.npz") as z:
                comp = TL.label_components(z["label"])
            src = dict(dms=str(DMS / f"{s}.npz"), dms_sha256=CM.sha256(DMS / f"{s}.npz"), classes=TL.FLAG)
        else:
            comp, src = user_components(s, man_shas)
        f = d / f"{s}.npz"
        np.savez_compressed(f, comp=comp.astype(np.int32))
        files[s] = dict(file=str(f), sha256=CM.sha256(f), comp_sha256=sha_arr(comp.astype(np.int32)), n_components=int(comp.max()),
                        mask_share=float((comp > 0).mean()), source=src)
        print(s, files[s]["n_components"], f"{100 * files[s]['mask_share']:.1f}%", flush=True)
    rule = dict(min_px=TL.MIN_COMP, dilate=TL.DILATE, connectivity=8, per="class" if a.setting == "automatic" else "selected SAM segment")
    (d / "manifest.json").write_text(json.dumps(dict(setting=a.setting, name=SETTING_NAME[a.setting], rule=rule, gate=gate, files=files), indent=1))
    print(d / "manifest.json", CM.sha256(d / "manifest.json"))


def load_comp(setting, stem):
    mp = OUT / "masks" / setting / "manifest.json"
    if not mp.exists():
        raise SystemExit(f"{mp}: run `masks --setting {setting}` first")
    m = json.loads(mp.read_text())
    e = m["files"].get(stem)
    if e is None or CM.sha256(e["file"]) != e["sha256"]:
        raise SystemExit(f"{stem}: mask file missing or changed since {mp}")
    if setting == "user" and not committed_in_reflection(m["gate"]["manifest_sha256"]):
        raise SystemExit("user-assisted gate no longer holds")
    return np.load(e["file"])["comp"], dict(mask_manifest=str(mp), mask_manifest_sha256=CM.sha256(mp), mask_file=e["file"], mask_sha256=e["sha256"])


# ---------------------------------------------------------------- run (GPU)
def arm_d():
    import pipeline_study as PS
    arm = PS.load_arm(PS.ARMS / f"{ARM_D}.json")
    _, flag, arm["_manifest"] = PS.bundle_ready(arm, "all80")
    return PS, arm, flag


def sigma_hat(I):
    valid = np.all((I > 1) & (I < 65000), -1)
    return float(np.median(TL.noise_sigma(I, valid)))


def k_dir(k):
    return f"k{k:g}"


def done(out, stem, lams):
    ds = [out / k_dir(v) / stem / f"{stem}_three_layer.json" for v in lams] + [out / "round1" / stem / f"{stem}_three_layer.json"]
    return all(p.exists() and json.loads(p.read_text()).get("status") == "completed" for p in ds)


def git_info():
    g = lambda *x: subprocess.run(["git", "-C", str(CM.CODEBASE), *x], capture_output=True, text=True).stdout.strip()
    return dict(commit=g("rev-parse", "HEAD"), dirty=g("status", "--porcelain", "--", "training/training", "training/tools/three_layer.py").splitlines())


def cmd_run(a):
    import torch
    from training import pd_solver as PD
    from phase7l_runs import DELTA, ETA, Q, S as S_STEP
    if not torch.cuda.is_available():
        raise SystemExit("run needs the GPU (training/run.sh)")
    stems = a.stems or glossy13()
    check_stems(stems)
    ks = [float(v) for v in (a.k or K_SIGMA)]
    PS, arm, flag = arm_d()
    out = Path(a.out) / a.round1 / a.setting
    gi = git_info()
    for stem in stems:
        if done(out, stem, ks):
            print(f"{stem}: done", flush=True)
            continue
        t0 = time.time()
        try:
            comp, mprov = load_comp(a.setting, stem)
            li, prov = PS.arm_inputs(arm, stem)
            lI, img = load_rgb_I(stem)
            sig = sigma_hat(np.exp(lI))
            lams = [k * sig for k in ks]
            res = TL.decompose(lI, li["n"], li["w"], li["regions"], li["eligible"], comp, lams, q=Q, lam=1.0, delta=DELTA, eta=ETA, round1=a.round1,
                               s=S_STEP, tol=PD.TOL, cap=a.cap, K=a.K, device="cuda",
                               log=lambda m: print(f"{stem} {a.setting} {m}", flush=True))
            base = dict(stem=stem, status="completed", setting=a.setting, setting_name=SETTING_NAME[a.setting], arm=ARM_D,
                        arm_file=arm["_path"], arm_sha256=arm["_sha256"], flag=flag, inputs=prov, image=str(img), image_sha256=CM.sha256(img),
                        mask=mprov, model="an_bg", lam=1.0, q=Q, delta=DELTA, eta=ETA, s=S_STEP, tol=PD.TOL, cap=a.cap, K=a.K,
                        sigma_hat=sig, round1=a.round1, q_body=TL.Q_BODY, stiff=TL.STIFF, w_relaxed=TL.W_RELAXED, stop_rel=TL.STOP_REL, link_frac=TL.LINK_FRAC, s_pct=TL.S_PCT, git=gi, env=CM.env_record("torch"))
            for key, r in res.items():
                kk = None if key == "round1" else ks[lams.index(key)]
                d = out / ("round1" if key == "round1" else k_dir(kk)) / stem
                TL.write_outputs(d, stem, r)
                rec = base | dict(k_sigma=kk, primary=(kk == K_PRIMARY), lam_S=r["lam_S"], rounds=r["rounds"], stopped=r["stopped"], n_rounds=len(r["rounds"]),
                                  linked_regions=len(r["assign"]), groups=len(r["group_comp"]), mask_px=int(r["M"].sum()),
                                  S_l1=float(r["S"].sum()), wall_seconds=time.time() - t0)
                tmp = d / f"{stem}_three_layer.json.tmp"
                tmp.write_text(json.dumps(rec, indent=1, default=float))
                os.replace(tmp, d / f"{stem}_three_layer.json")
            torch.cuda.empty_cache()
            print(f"{stem} {a.setting}: done in {time.time() - t0:.0f}s", flush=True)
        except SystemExit:
            raise
        except Exception:
            d = out / "_failed"
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{stem}.json").write_text(json.dumps(dict(stem=stem, status="failed", error=traceback.format_exc()), indent=1))
            print(f"{stem} {a.setting}: FAILED", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("noise")
    m = sp.add_parser("masks")
    m.add_argument("--setting", choices=SETTINGS, required=True)
    m.add_argument("--stems", nargs="*")
    r = sp.add_parser("run")
    r.add_argument("--setting", choices=SETTINGS, required=True)
    r.add_argument("--round1", choices=("A", "B"), required=True)
    r.add_argument("--stems", nargs="*")
    r.add_argument("--k", nargs="*", type=float, help="multiples of σ̂ (default the registered 1 2 4)")
    r.add_argument("--cap", type=int, default=CAP)
    r.add_argument("--K", type=int, default=K)
    r.add_argument("--out", default=str(OUT / "runs"))
    a = ap.parse_args()
    dict(noise=cmd_noise, masks=cmd_masks, run=cmd_run)[a.cmd](a)


if __name__ == "__main__":
    main()
