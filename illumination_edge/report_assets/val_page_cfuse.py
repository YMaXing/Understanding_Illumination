"""Val comparison page (Stage 6) with c_fuse_q02 added beside configuration 3, d and c: one self-contained HTML file
(da3 env), read-only on pipeline_study. val_page.py and its page are unchanged; this script is its copy plus the fourth arm.

    python val_page_cfuse.py [--long 800] [--quality 80]

c_fuse_q02 (pipeline-study 4b091f2 build, 471aaf2 result): cue fusion on c (contour session round 9), val images scored
with the all-60 model. Its numbers come from eval/cfuse_val (same configuration 3 and c rows as Stage 6, checked) and
eval/cfuse (paired differences against c). Solves: runs/c_fuse_q02.g_none.r_frozen, or .cap40k where the stability rule
continued the image (the eval's checks say which). The R / L display divisors stay those of the three original arms, so
every original panel is unchanged.

Val images only (development data since Stage 6); nothing from the test split. Arms: configuration 3 (its stored 20k
val solves, batch_cfg3), d (soft step + confidence) and c (discrete + confidence), the solves Stage 6 scored
(final.d_long, info.c_long: 20k, or the 40k continuation where the stability rule continued the image).

Sources (all read-only):
  - eval/stage6/results.json, rows.json (Stage 6 results entry 87f7ae3): scope numbers, per-image S, per-pair calls at
    tau* 0.30. Per-image ER_i / ER_m are counted from rows.json and checked to reproduce the stored per-image S.
  - eval/stage6_diag/results.json (d807f41) and eval/strength/results.json (64317e3): the numbers in the diagnosis.
  - solves: runs/<bundle>[.cap40k]/<stem>/<stem>_optimum.npz (log_R, log_L); configuration 3:
    codebase/training/outputs/phase7m/M/batch_cfg3/<stem>/<stem>_optimum.npz.
  - weights: bundles/<bundle>/<stem>.npz (w); configuration 3: batch_cfg3/<stem>/bundle/<stem>.npz (w).
  - pair coordinates: annotations-v1.1 (git show), matched to the rows by pair id.
Display: R and L share one scale per image across the three arms (stated on the page); relaxation 1 - w on one fixed
scale [0, 0.95] for every image. JPEG via OpenCV (RGB->BGR explicit).
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import argparse
import base64
import html
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from ra_common import OUT, PROJECT, Part

PS = PP.root("pipeline_study")
CFG3_DIR = PP.legacy("codebase") / "training" / "outputs" / "phase7m" / "M" / "batch_cfg3"
REF, RD, RC = "cfg3.batch20k", "final.d_long", "info.c_long"
ARMS = [  # key, run in Stage 6, bundle id, label, colour (report palette: cfg3 grey, d = soft step + conf., c = discrete + conf.)
    ("cfg3", REF, None, "configuration 3", "#4D4D4D"),
    ("d", RD, "d_soft_conf.g_none.r_frozen", "d · soft step + confidence", "#009E73"),
    ("c", RC, "c_disc_conf.g_none.r_frozen", "c · discrete + confidence", "#E69F00"),
]
CF = ("cf", "c_fuse_q02", "c_fuse_q02.g_none.r_frozen", "c_fuse_q02 · c + cue fusion (q02)", "#0072B2")
ARMS4 = ARMS + [CF]
TYPE_COL = {"i": (86, 180, 233), "m": (204, 121, 167)}  # RGB: shadow sky blue, material reddish purple (Okabe-Ito)
TYPE_NAME = {"i": "shadow", "m": "material"}
BAD = "taiwei_cui_084"


def pts(v):
    return f"{100 * v:.1f}"


def sgn(v, nd=2):
    return f"{v:+.{nd}f}".replace("-", "−")


def ci(c, nd=2, scale=1.0):
    return f"[{sgn(c[0] * scale, nd)}, {sgn(c[1] * scale, nd)}]"


def jpeg(rgb_u8, long_side, q):
    h, w = rgb_u8.shape[:2]
    s = long_side / max(h, w)
    im = cv2.resize(rgb_u8, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else rgb_u8
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    assert ok
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def tone(x, p):
    return (np.clip(x / p, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)


def magma_lut():
    import matplotlib
    lut = (matplotlib.colormaps["magma"](np.linspace(0, 1, 256))[:, :3] * 255 + 0.5).astype(np.uint8)
    return lut


def overlay_svg(W, H, pairs, calls_ref, calls_arm, cls, own=False):
    """Inline SVG over the input (viewBox = image pixels). pairs: (id, kind, A, B); calls_*: id -> fail (eligible only).
    own=True: configuration 3's own calls (filled = fails, hollow = passes)."""
    n = dict(newfail={"i": 0, "m": 0}, newpass={"i": 0, "m": 0})
    key = (lambda p: calls_ref[p[0]]) if own else (lambda p: calls_ref[p[0]] != calls_arm[p[0]])
    out = []
    for pid, kind, A, B in sorted(pairs, key=key):  # highlighted pairs drawn last (on top); styles are page CSS classes
        f0, f1 = calls_ref[pid], calls_arm[pid]
        if own:
            state = "fail" if f0 else "same"
        else:
            state = "same" if f0 == f1 else ("newfail" if f1 else "newpass")
            if state != "same":
                n[state][kind] += 1
        hi = "x" if state != "same" else "s"
        seg = f"x1={A[0]} y1={A[1]} x2={B[0]} y2={B[1]}"
        out.append(f"<line class=h{hi} {seg} /><line class={kind}{hi} {seg} />")
        r = 10 if state != "same" else 8
        for x, y in (A, B):
            shape = (lambda rr, c: f"<circle class={c} cx={x} cy={y} r={rr} />") if kind == "i" else \
                    (lambda rr, c: f"<rect class={c} x={x - rr} y={y - rr} width={2 * rr} height={2 * rr} />")
            if state == "same":
                out.append(shape(r, "ho") + shape(r, f"{kind}o"))
            elif state in ("newfail", "fail"):
                out.append(shape(r, f"{kind}f"))
            else:
                out.append(shape(r + 2.5, "pr") + shape(r, f"{kind}p"))
    svg = f"<svg class='ov {cls}' viewBox='0 0 {W} {H}' preserveAspectRatio='none' aria-hidden=true>" + "".join(out) + "</svg>"
    return svg, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--long", type=int, default=800)
    ap.add_argument("--quality", type=int, default=80)
    ap.add_argument("--out", default=str(OUT / "val_page" / "val_comparison_stage6_cfuse.html"))
    a = ap.parse_args()
    P = Part("val_page_cfuse", "Val comparison page (Stage 6) with c_fuse_q02, configuration 3 vs d vs c vs c_fuse_q02")
    res = P.json(PS / "eval" / "stage6" / "results.json", "87f7ae3", "0cbee1117ae97fe52dc5")
    rows = P.json(PS / "eval" / "stage6" / "rows.json", "87f7ae3", "ad5f1244ab888099d93d")
    diag = P.json(PS / "eval" / "stage6_diag" / "results.json", "d807f41", "7f95c8e27515ad312")
    strg = P.json(PS / "eval" / "strength" / "results.json", "64317e3", "d0b5da9a1bef6229c9ed")
    fres = P.json(PS / "eval" / "cfuse_val" / "results.json", "471aaf2", "69c91ab7")
    frows = P.json(PS / "eval" / "cfuse_val" / "rows.json", "471aaf2", "ec6becd8")
    fpool = P.json(PS / "eval" / "cfuse" / "results.json", "471aaf2", "08cfe69f")
    assert fres["ref"] == REF
    for s in rows[REF]:   # configuration 3 and c: the c_fuse eval's rows equal Stage 6's
        for a3, b3 in ((REF, REF), (RC, "c_long")):
            if [(x["id"], x["fail0.30"], x["el0.30"]) for x in rows[a3][s]] != [(x["id"], x["fail0.30"], x["el0.30"]) for x in frows[b3][s]]:
                P.mismatches.append(f"{s}: {a3} rows differ between stage6 and cfuse_val")
    for sc in ("val_without_084", "val"):
        P.check(f"{sc} cfg3 S (cfuse_val vs stage6)", res["scopes"][sc]["runs"][REF]["S"]["value"], fres["scopes"][sc]["runs"][REF]["S"]["value"], 1e-9)
    P.check("c_fuse_q02 - c w/o 084", -0.80, fpool["compare"]["c_fuse_q02 - c"]["val_without_084"]["split"]["value"], 0.005)
    assert res["ref"] == REF
    val = res["scopes"]["val"]["images"]
    assert len(val) == 20 and BAD in val
    assert res["scopes"]["val_without_084"]["images"] == [s for s in val if s != BAD]

    # ------------------------------------------------ numbers against the results entries
    S = {sc: res["scopes"][sc]["runs"] for sc in ("val_without_084", "val")}
    for sc, (s3, sd, ds, dsl, dsh, dei, dem) in {"val_without_084": (34.34, 35.78, 1.43, -0.55, 3.34, 5.58, -2.71),
                                                  "val": (35.27, 36.28, 1.01, -0.82, 2.86, 6.75, -4.73)}.items():
        P.check(f"{sc} cfg3 S", s3, S[sc][REF]["S"]["value"], 0.005)
        P.check(f"{sc} d S", sd, S[sc][RD]["S"]["value"], 0.005)
        v = S[sc][RD]["vs_ref"]
        P.check(f"{sc} d dS", ds, v["S"]["value"], 0.005)
        P.check(f"{sc} d dS lo", dsl, v["S"]["ci"][0], 0.005)
        P.check(f"{sc} d dS hi", dsh, v["S"]["ci"][1], 0.005)
        P.check(f"{sc} d dER_i", dei, v["ER_i@0.30"]["value"], 0.005, 100)
        P.check(f"{sc} d dER_m", dem, v["ER_m@0.30"]["value"], 0.005, 100)
    vc = S["val_without_084"][RC]
    P.check("c S w/o 084", 34.18, vc["S"]["value"], 0.005)
    P.check("c dS w/o 084", -0.16, vc["vs_ref"]["S"]["value"], 0.005)
    P.check("c dS lo", -1.42, vc["vs_ref"]["S"]["ci"][0], 0.005)
    P.check("c dS hi", 1.02, vc["vs_ref"]["S"]["ci"][1], 0.005)
    dc = res["compare"][f"{RD} - {RC}"]
    P.check("d - c w/o 084", 1.59, dc["val_without_084"]["split"]["value"], 0.005)
    P.check("d - c lo", 0.47, dc["val_without_084"]["split"]["ci"][0], 0.005)
    P.check("d - c hi", 2.94, dc["val_without_084"]["split"]["ci"][1], 0.005)
    nf = diag["new_fail_cases"]
    P.check("d relaxed new fails w/o 084", 32, nf["d_without_084"]["relaxed (solve side)"], 0)
    P.check("d relaxed new fails val", 36, nf["d"]["relaxed (solve side)"], 0)
    sup = diag["supplementary_strength"]
    P.check("median d relax on new fails", 0.730, sup["new_fail_relaxed_d_relax"]["median"], 0.0005)
    P.check("cfg3 relax same pairs", 0.950, sup["new_fail_relaxed_cfg3_relax"]["median"], 0.0005)
    it2 = strg["item2"]["i"]
    conf_share = (it2["source"]["confidence suppression (inside the cone)"] + it2["source"]["cone alignment (outside the cone)"]) / it2["n"]
    P.check("partial shadow share from confidence (train)", 70, 100 * conf_share, 0.5)
    P.check("train dER_m d vs cfg3 (60)", -8.84, strg["item1"]["total_dERm_d_vs_cfg3"]["value"], 0.005)

    # ------------------------------------------------ per image
    lut = magma_lut()
    blocks, index_rows = [], []
    sha_note = []
    for stem in val:
        ann = json.loads(subprocess.run(["git", "-C", str(PP.legacy("codebase")), "show", f"annotations-v1.1:metrics/annotations/{stem}.json"],
                                        check=True, capture_output=True, text=True).stdout)
        assert ann["split"] == "val", stem
        coords = {p["id"]: (p["type"], (p["A"]["x"], p["A"]["y"]), (p["B"]["x"], p["B"]["y"])) for p in ann["pairs"]}
        rr = {k: rows[run][stem] for k, run, *_ in ARMS}
        rr["cf"] = frows[CF[1]][stem]
        ids = [p["id"] for p in rr["cfg3"]]
        for k in rr:
            assert [p["id"] for p in rr[k]] == ids
        el = {p["id"] for p in rr["cfg3"] if p["kind"] in "im" and p["el0.30"]}
        for k in rr:
            assert el == {p["id"] for p in rr[k] if p["kind"] in "im" and p["el0.30"]}, (stem, k)
        calls = {k: {p["id"]: bool(p["fail0.30"]) for p in rr[k] if p["id"] in el} for k in rr}
        pairs = []
        for p in rr["cfg3"]:
            if p["id"] in el:
                kind, A, B = coords[p["id"]]
                assert kind == p["kind"], (stem, p["id"])
                pairs.append((p["id"], kind, A, B))
        # per-image rates from the rows, checked against the stored per-image S
        stats = {}
        for k, run, *_ in ARMS4:
            er = {}
            for t in "im":
                e = [p for p in rr[k] if p["kind"] == t and p["id"] in el]
                er[t] = (sum(p["fail0.30"] for p in e) / len(e), len(e)) if e else (None, 0)
            s_img = None if None in (er["i"][0], er["m"][0]) else 100 * (er["i"][0] + er["m"][0]) / 2
            stored = (fres if k == "cf" else res)["per_image_S"][stem]["S"][run]
            if (s_img is None) != (stored is None) or (s_img is not None and abs(s_img - stored) > 1e-9):
                P.mismatches.append(f"{stem} {run}: S from rows {s_img} vs stored per-image S {stored}")
            stats[k] = dict(S=stored, er=er)

        # solves and weights
        sol, wts = {}, {}
        for k, run, bundle, *_ in ARMS4:
            chk = (fres if k == "cf" else res)["checks"][run][stem]
            if k == "cfg3":
                f = CFG3_DIR / stem / f"{stem}_optimum.npz"
                wf = CFG3_DIR / stem / "bundle" / f"{stem}.npz"
            else:
                folder = PS / "runs" / (bundle + (".cap40k" if chk["it"] == 40000 else ""))
                f = folder / stem / f"{stem}_optimum.npz"
                wf = PS / "bundles" / bundle / f"{stem}.npz"
                oj = json.loads((f.parent / f"{stem}_optimum.json").read_text())
                assert oj["it"] == chk["it"] and oj["arm"] == bundle, (stem, k, oj["it"], chk["it"])
            P.src(f, "Stage 6 solve (read-only)" if k != "cf" else "c_fuse_q02 val solve as eval/cfuse_val scored it (read-only)")
            if Path(chk["file"]).exists() and Path(chk["file"]).resolve() != f.resolve():
                h_scored = P.sources[str(f)]["sha256"]
                import hashlib
                if hashlib.sha256(Path(chk["file"]).read_bytes()).hexdigest() != h_scored:
                    P.mismatches.append(f"{stem} {k}: solve read ({f}) differs from the file Stage 6 scored ({chk['file']})")
            elif not Path(chk["file"]).exists():
                sha_note.append(f"{stem} {k}: scored path gone; used {f} (it {chk['it']})")
            if chk["it"] == 40000:
                stats[k]["cap"] = 40000
            z = np.load(f)
            sol[k] = (z["log_R"].astype(np.float64), z["log_L"].astype(np.float64))
            P.src(wf, "weight bundle (read-only)")
            wts[k] = np.load(wf)["w"].astype(np.float64)
        # cfg3 batch bundle weight equals the study's arm-a bundle weight (informational check)
        wa = np.load(PS / "bundles" / "a_cfg3.g_none.r_frozen" / f"{stem}.npz")["w"]
        if not np.array_equal(wa.astype(np.float64), wts["cfg3"]):
            P.notes.append(f"{stem}: batch_cfg3 bundle w differs from bundles/a_cfg3.g_none.r_frozen w (max |Δ| {np.abs(wa - wts['cfg3']).max():.3g})")

        img_path = Path(json.loads((PS / "runs" / ARMS[1][2] / stem / f"{stem}_optimum.json").read_text())["inputs"]["image"])
        P.src(img_path, "canonical image")
        rgb = cv2.cvtColor(cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB).astype(np.float64)
        H, W = rgb.shape[:2]
        assert (W, H) == (ann["width"], ann["height"]) and all(sol[k][0].shape[:2] == (H, W) for k in sol)
        inp = tone(rgb, np.percentile(rgb, 99.5))
        orig = [k for k, *_ in ARMS]          # divisors from the three original arms only: their panels stay unchanged
        pR = np.percentile(np.concatenate([np.exp(sol[k][0]).ravel() for k in orig]), 99.5)
        pL = np.percentile(np.concatenate([np.exp(sol[k][1]).ravel() for k in orig]), 99.5)

        cells = {"input": jpeg(inp, a.long, a.quality)}
        counts = {}
        for k in ("d", "c"):
            cells[f"ov_{k}"], counts[k] = overlay_svg(W, H, pairs, calls["cfg3"], calls[k], f"ov-{k}")
        cells["ov_cfg3"] = overlay_svg(W, H, pairs, calls["cfg3"], calls["cfg3"], "ov-3", own=True)[0]
        counts["cf"] = overlay_svg(W, H, pairs, calls["cfg3"], calls["cf"], "ov-f")[1]
        counts["cf_vs_c"] = overlay_svg(W, H, pairs, calls["c"], calls["cf"], "ov-fc")[1]
        for k in sol:
            cells[f"R_{k}"] = jpeg(tone(np.exp(sol[k][0]), pR), a.long, a.quality)
            cells[f"L_{k}"] = jpeg(tone(np.exp(sol[k][1]), pL), a.long, a.quality)
            relax = np.clip(1 - wts[k], 0, 0.95) / 0.95
            cells[f"X_{k}"] = jpeg(lut[(relax * 255 + 0.5).astype(np.uint8)], a.long, a.quality)
        blocks.append(dict(stem=stem, cells=cells, stats=stats, counts=counts, pR=pR, pL=pL, n_i=stats["cfg3"]["er"]["i"][1],
                           n_m=stats["cfg3"]["er"]["m"][1]))
        print(stem, "done", flush=True)

    # ------------------------------------------------ page
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(blocks, res, a, conf_share, sup, nf, fres, fpool), encoding="utf-8")
    size = out.stat().st_size
    P.add("page", out.name, f"Val comparison page (Stage 6) with c_fuse_q02: configuration 3, d, c and c_fuse_q02 on the 20 val images; {size / 1e6:.2f} MB.",
          [str(out)], [str(PS / "eval" / "stage6" / "results.json"), str(PS / "eval" / "stage6" / "rows.json"),
                       str(PS / "eval" / "cfuse_val" / "results.json"), str(PS / "eval" / "cfuse_val" / "rows.json"), str(PS / "eval" / "cfuse" / "results.json")],
          flag084="taiwei_cui_084 shown and marked (known bad-ISD image)", extra=dict(bytes=size, notes=sha_note))
    P.write()
    print(out, f"{size} bytes ({size / 2**20:.2f} MiB)")


def fmt_er(e):
    v, n = e
    return "–" if v is None else f"{pts(v)} <span class=n>({n})</span>"


def render(blocks, res, a, conf_share, sup, nf, fres, fpool):
    e = html.escape
    sc = {k: res["scopes"][k]["runs"] for k in ("val_without_084", "val")}

    def summ_rows(scope, label):
        r = sc[scope]
        out = []
        for k, run, _, name, col in ARMS:
            v = r[run]
            s = f"{v['S']['value']:.2f} <span class=ci>[{v['S']['ci'][0]:.2f}, {v['S']['ci'][1]:.2f}]</span>"
            if run == REF:
                d = dei = dem = "reference"
            else:
                vr = v["vs_ref"]
                d = f"<b>{sgn(vr['S']['value'])}</b> <span class=ci>{ci(vr['S']['ci'])}</span>"
                dei = f"{sgn(100 * vr['ER_i@0.30']['value'])} <span class=ci>{ci(vr['ER_i@0.30']['ci'], scale=100)}</span>"
                dem = f"{sgn(100 * vr['ER_m@0.30']['value'])} <span class=ci>{ci(vr['ER_m@0.30']['ci'], scale=100)}</span>"
            out.append(f"<tr><td>{label if k == 'cfg3' else ''}</td><td><span class=sw style='background:{col}'></span>{e(name)}</td>"
                       f"<td>{s}</td><td>{d}</td><td>{pts(v['ER_i@0.30']['value'])}</td><td>{dei}</td><td>{pts(v['ER_m@0.30']['value'])}</td><td>{dem}</td></tr>")
        dc = res["compare"][f"{RD} - {RC}"][scope]["split"]
        out.append(f"<tr class=dc><td></td><td>d − c (paired)</td><td></td><td><b>{sgn(dc['value'])}</b> <span class=ci>{ci(dc['ci'])}</span></td>"
                   f"<td colspan=4></td></tr>")
        _, run, _, name, col = CF
        v = fres["scopes"][scope]["runs"][run]
        vr = v["vs_ref"]
        out.append(f"<tr class=cf><td></td><td><span class=sw style='background:{col}'></span>{e(name)}</td>"
                   f"<td>{v['S']['value']:.2f} <span class=ci>[{v['S']['ci'][0]:.2f}, {v['S']['ci'][1]:.2f}]</span></td>"
                   f"<td><b>{sgn(vr['S']['value'])}</b> <span class=ci>{ci(vr['S']['ci'])}</span></td>"
                   f"<td>{pts(v['ER_i@0.30']['value'])}</td><td>{sgn(100 * vr['ER_i@0.30']['value'])} <span class=ci>{ci(vr['ER_i@0.30']['ci'], scale=100)}</span></td>"
                   f"<td>{pts(v['ER_m@0.30']['value'])}</td><td>{sgn(100 * vr['ER_m@0.30']['value'])} <span class=ci>{ci(vr['ER_m@0.30']['ci'], scale=100)}</span></td></tr>")
        fc = fpool["compare"]["c_fuse_q02 - c"][scope if scope != "val" else "val20"]
        out.append(f"<tr class=dc><td></td><td>c_fuse_q02 − c (paired)</td><td></td><td><b>{sgn(fc['split']['value'])}</b> <span class=ci>{ci(fc['split']['ci'])}</span></td>"
                   f"<td></td><td>{sgn(fc['ER_i']['value'])} <span class=ci>{ci(fc['ER_i']['ci'])}</span></td><td></td>"
                   f"<td>{sgn(fc['ER_m']['value'])} <span class=ci>{ci(fc['ER_m']['ci'])}</span></td></tr>")
        return "\n".join(out)

    n_wo = res["scopes"]["val_without_084"]["n_images"]
    summary = f"""
<table class=summ>
<thead><tr><th>scope</th><th>arm</th><th>S (lower is better) [95% CI]</th><th>ΔS vs configuration 3</th><th>ER<sub>shadow</sub> %</th><th>Δ</th><th>ER<sub>material</sub> %</th><th>Δ</th></tr></thead>
<tbody>
{summ_rows("val_without_084", f"<b>val without 084 ({n_wo})</b><br><span class=n>decision scope</span>")}
<tr class=gap><td colspan=8></td></tr>
{summ_rows("val", "val including 084 (20)")}
</tbody></table>
<p class=small>S = 100 × (ER<sub>shadow</sub> + ER<sub>material</sub>) / 2 at τ* 0.30, failure rates pooled over the scope's eligible pairs;
CIs are image bootstraps (2000 resamples), paired for the differences. Stage 6 results entry (2026-12-13, commit 87f7ae3):
the final pipeline (d) is <b>not confirmed</b> on val (the registered test was ΔS &lt; 0 with the CI excluding 0 on val without 084);
its shadow guards fail (shadow-pair mean error +5.28 [+1.17, +9.01]); configuration 3 stays the default. This was val look 1; val is now development data.
Scored solutions: 20k iterations, or 40k where the stability rule continued an image (d: 3 images, c: 4); S did not change on any of them.
<b>c_fuse_q02</b> was added after Stage 6 (development data, not a val confirmation): its rows come from eval/cfuse_val (configuration 3 and c identical to Stage 6's,
checked) and its paired differences against c from eval/cfuse (pipeline-study 471aaf2); 4 of its val images use the 40k continuation.</p>
"""
    arms = """
<ul class=arms>
<li><span class=sw style='background:#4D4D4D'></span><b>configuration 3</b> (the default): smoothness relaxed at 0.95 within a 2 px band of the frozen
discrete shadow-step detector's edges, switched off where the material detector fires (binary subtraction); weight floor 0.05.
Its stored 20k val solves.</li>
<li><span class=sw style='background:#E69F00'></span><b>c · discrete + confidence</b>: the same discrete step band (relaxation 0.95),
multiplied by (1 − material confidence); the confidence is a logistic of the material detector's strength, spread over a few pixels,
so material evidence dims the relaxation gradually instead of cutting it.</li>
<li><span class=sw style='background:#009E73'></span><b>d · soft step + confidence</b> (Stage 6's final pipeline): relaxation = 0.95 × a soft
step strength (the step detector with every hard threshold replaced by a logistic, no thinning), times the same kind of
(1 − material confidence). Geometry none and frozen regions for both c and d.</li>
<li><span class=sw style='background:#0072B2'></span><b>c_fuse_q02 · c + cue fusion</b> (exploratory, added after Stage 6): c's weight, with the relaxation
removed within 5 px of c-relaxed edge points that a gradient-boosted model of 13 label-free cues (step, confidence, cone angle, α, SAM 2.1 segment
cues, texture, ceiling-contour call) scores as material (P ≥ 0.826, the threshold that loses 2 % of c-relaxed shadow pairs out of fold on train).
The cue set was chosen on the 60 train images; val images use the model refit on all 60, so val is out of sample for the model but not for the cue choice.</li>
</ul>"""
    diagnosis = f"""
<p class=diag><b>Diagnosis.</b> d relaxes many detected shadow edges only partway: on val, {nf['d_without_084']['relaxed (solve side)']} of the 42 shadow pairs it newly fails
without 084 are relaxed edges the solver no longer separates, at a median relaxation of {sup['new_fail_relaxed_d_relax']['median']:.2f} against configuration 3's
{sup['new_fail_relaxed_cfg3_relax']['median']:.2f}, and on train {100 * conf_share:.0f} % of d's partial shadow relaxation comes from the confidence term, not the soft step.
That partial relaxation protected material edges on train (ΔER<sub>material</sub> −8.84 points on the 60) but costs shadows on val
(ΔER<sub>shadow</sub> +5.58 points without 084), where the material gain is smaller and not significant.</p>"""
    mapping = f"""
<p class=small><b>Display mapping.</b> Input: linear image ÷ its 99.5th percentile, clipped to [0, 1], gamma 1/2.2.
<b>R and L:</b> exp(log R) and exp(log L) from each solve, per channel; for each image one divisor p<sub>R</sub> = the 99.5th percentile of exp(log R)
pooled over all pixels and channels of the <i>three</i> arms' R (likewise p<sub>L</sub> for L); then clip to [0, 1] and gamma 1/2.2.
So within a row, R panels (and L panels) are on the same scale, and brightness differences between arms are in the solutions, not the display.
The divisors are computed from configuration 3, d and c only (as on the original page); c_fuse_q02's R and L use the same divisors.
The divisors are printed under each row. <b>Relaxation 1 − w:</b> the arm's smoothness weight w (from its bundle), magma colour scale fixed at
[0, 0.95] for every image: <span class=cbar></span> 0 (full smoothness) … 0.95 (fully relaxed).
Click any image to enlarge it (800 px).</p>"""
    legend = """
<div class=legend><b>Pair overlay</b> (eligible pairs at τ* 0.30; pairs annotated in annotations-v1.1):
<span class=k><svg width=46 height=14><line x1=6 y1=7 x2=40 y2=7 stroke=#000 stroke-width=3 /><line x1=6 y1=7 x2=40 y2=7 stroke=#56B4E9 stroke-width=1 /><circle cx=6 cy=7 r=4.5 fill=none stroke=#56B4E9 stroke-width=1.5 /><circle cx=40 cy=7 r=4.5 fill=none stroke=#56B4E9 stroke-width=1.5 /></svg> shadow pair (circles)</span>
<span class=k><svg width=46 height=14><line x1=6 y1=7 x2=40 y2=7 stroke=#000 stroke-width=3 /><line x1=6 y1=7 x2=40 y2=7 stroke=#CC79A7 stroke-width=1 /><rect x=1.5 y=2.5 width=9 height=9 fill=none stroke=#CC79A7 stroke-width=1.5 /><rect x=35.5 y=2.5 width=9 height=9 fill=none stroke=#CC79A7 stroke-width=1.5 /></svg> material pair (squares)</span>
<span class=k>hollow, thin = same call as configuration 3</span>
<span class=k><svg width=16 height=16><circle cx=8 cy=8 r=6 fill=#56B4E9 stroke=#000 stroke-width=1 /></svg> filled in the type colour = <b>newly failing</b> under the arm</span>
<span class=k><svg width=18 height=18><circle cx=9 cy=9 r=7.5 fill=none stroke=#000 stroke-width=1 /><circle cx=9 cy=9 r=6 fill=#fff stroke=#56B4E9 stroke-width=2 /></svg> filled white = <b>newly passing</b> under the arm</span>
<span class=k>(configuration 3 view: hollow = passes, filled = fails)</span>
</div>"""

    idx = []
    for b in blocks:
        st = b["stats"]
        sfmt = lambda k: "–" if st[k]["S"] is None else f"{st[k]['S']:.1f}"
        dd = lambda k: "–" if st[k]["S"] is None else sgn(st[k]["S"] - st["cfg3"]["S"], 1)
        bad = " <span class=bad>known bad-ISD image</span>" if b["stem"] == BAD else ""
        dfc = "–" if st["cf"]["S"] is None else sgn(st["cf"]["S"] - st["c"]["S"], 1)
        idx.append(f"<tr><td><a href='#{b['stem']}'>{b['stem']}</a>{bad}</td><td>{b['n_i']}</td><td>{b['n_m']}</td><td>{sfmt('cfg3')}</td>"
                   f"<td>{sfmt('d')}</td><td>{dd('d')}</td><td>{sfmt('c')}</td><td>{dd('c')}</td><td>{sfmt('cf')}</td><td>{dd('cf')}</td><td>{dfc}</td></tr>")
    index = ("<table class=idx><thead><tr><th>image</th><th>shadow pairs</th><th>material pairs</th><th>S cfg3</th><th>S d</th><th>ΔS d</th>"
             "<th>S c</th><th>ΔS c</th><th>S c_fuse_q02</th><th>ΔS c_fuse_q02 vs cfg3</th><th>ΔS c_fuse_q02 vs c</th></tr></thead><tbody>" + "\n".join(idx) + "</tbody></table>"
             "<p class=small>Per-image S from the Stage 6 rows (identical to the stored per-image S). baskar_akilan_056 has no eligible shadow pair, so it has no per-image S;"
             " its material pairs still count in the pooled scope numbers.</p>")

    def img(src, cap, cls=""):
        return f"<figure class='{cls}'><img loading=lazy src='{src}' alt='{e(cap)}'><figcaption>{cap}</figcaption></figure>"

    rows_html = []
    for b in blocks:
        c, st, stem = b["cells"], b["stats"], b["stem"]
        bad = stem == BAD
        head = f"<h3 id='{stem}'>{stem}" + (" <span class=bad>known bad-ISD image (excluded from the decision scope)</span>" if bad else "") + "</h3>"
        inp = ("<div class=inp><div class=stack>"
               f"<img loading=lazy src='{c['input']}' alt='input with pair overlay'>{c['ov_d']}{c['ov_c']}{c['ov_cfg3']}</div>"
               "<figcaption>input · <span class=ov-d>pairs: d vs cfg3</span><span class=ov-c>pairs: c vs cfg3</span>"
               "<span class=ov-3>pairs: cfg3 calls</span><span class=ov-0>no overlay</span></figcaption></div>")
        groups = []
        for k, run, _, name, col in ARMS4:
            g = (f"<div class=grp style='border-top-color:{col}'><div class=gname>{e(name)}</div><div class=g3>"
                 + img(c[f"R_{k}"], "R") + img(c[f"L_{k}"], "L") + img(c[f"X_{k}"], "1 − w") + "</div></div>")
            groups.append(g)
        trs = []
        for k, run, _, name, col in ARMS:
            s = st[k]
            Sv = "–" if s["S"] is None else f"{s['S']:.1f}"
            dS = "" if k == "cfg3" or s["S"] is None else f" ({sgn(s['S'] - st['cfg3']['S'], 1)})"
            if k == "cfg3":
                chg = "reference"
            else:
                n = b["counts"][k]
                chg = (f"shadow: {n['newfail']['i']} newly failing, {n['newpass']['i']} newly passing · "
                       f"material: {n['newfail']['m']} newly failing, {n['newpass']['m']} newly passing")
            cap = " · 40k solution" if s.get("cap") == 40000 else ""
            trs.append(f"<tr><td><span class=sw style='background:{col}'></span>{e(name)}{cap}</td><td><b>{Sv}</b>{dS}</td>"
                       f"<td>{fmt_er(s['er']['i'])}</td><td>{fmt_er(s['er']['m'])}</td><td class=chg>{chg}</td></tr>")
        k, run, _, name, col = CF
        s = st["cf"]
        Sv = "–" if s["S"] is None else f"{s['S']:.1f}"
        d3 = "" if s["S"] is None else f" ({sgn(s['S'] - st['cfg3']['S'], 1)}; vs c {sgn(s['S'] - st['c']['S'], 1)})"
        def der(t):
            v, n = s["er"][t]
            if v is None:
                return "–"
            return (f"{pts(v)} <span class=n>({n})</span> <span class=ci>Δ cfg3 {sgn(100 * (v - st['cfg3']['er'][t][0]), 1)},"
                    f" Δ c {sgn(100 * (v - st['c']['er'][t][0]), 1)}</span>")
        n3, nc = b["counts"]["cf"], b["counts"]["cf_vs_c"]
        chg = (f"vs cfg3 · shadow: {n3['newfail']['i']} newly failing, {n3['newpass']['i']} newly passing · material: {n3['newfail']['m']} newly failing, "
               f"{n3['newpass']['m']} newly passing<br>vs c · shadow: {nc['newfail']['i']} newly failing, {nc['newpass']['i']} newly passing · "
               f"material: {nc['newfail']['m']} newly failing, {nc['newpass']['m']} newly passing")
        cap = " · 40k solution" if s.get("cap") == 40000 else ""
        trs.append(f"<tr class=cfr><td><span class=sw style='background:{col}'></span>{e(name)}{cap}</td><td><b>{Sv}</b>{d3}</td>"
                   f"<td>{der('i')}</td><td>{der('m')}</td><td class=chg>{chg}</td></tr>")
        tbl = ("<table class=st><thead><tr><th>arm</th><th>S (Δ vs cfg3)</th><th>ER<sub>shadow</sub> % (eligible)</th>"
               "<th>ER<sub>material</sub> % (eligible)</th><th>calls changed against configuration 3</th></tr></thead><tbody>"
               + "".join(trs) + f"</tbody></table><p class=small>Display divisors for this row: p<sub>R</sub> = {b['pR']:.4g}, p<sub>L</sub> = {b['pL']:.4g}.</p>")
        rows_html.append(f"<section class='row{' badrow' if bad else ''}'>{head}<div class=strip>{inp}{''.join(groups)}<div class=tbl>{tbl}</div></div></section>")

    css = """
body{font-family:system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;color:#1a1a1a;margin:0;background:#fff;font-size:15px;line-height:1.45}
main{max-width:1900px;margin:0 auto;padding:18px 22px 60px}
h1{font-size:24px;margin:4px 0 2px}h2{font-size:19px;margin:26px 0 8px;border-bottom:1px solid #ddd;padding-bottom:3px}
h3{font-size:16px;margin:0 0 6px}
.sub{color:#555;margin:0 0 14px}
.small{font-size:13px;color:#444;max-width:1300px}
.n{color:#777;font-size:12px}.ci{color:#666;font-size:12.5px}
table{border-collapse:collapse;font-size:14px}th,td{padding:3px 9px;text-align:left;vertical-align:top}
thead th{border-bottom:1.5px solid #999;font-weight:600}
.summ td:nth-child(n+3),.summ th:nth-child(n+3),.idx td:nth-child(n+2),.idx th:nth-child(n+2){text-align:right}
.summ tr.dc td{border-top:1px dashed #bbb;color:#333}.summ tr.gap td{height:10px}
.sw{display:inline-block;width:11px;height:11px;border-radius:2px;margin-right:6px;vertical-align:-1px}
.arms{padding-left:18px;max-width:1300px}.arms li{margin:4px 0;list-style:none}
.diag{background:#f6f6f2;border-left:4px solid #4D4D4D;padding:8px 12px;max-width:1300px}
.bad{background:#fdecea;color:#9a1c12;border:1px solid #e9a39b;border-radius:3px;font-size:12px;padding:0 5px;font-weight:600;margin-left:6px}
.cbar{display:inline-block;width:150px;height:11px;vertical-align:-1px;border:1px solid #999;
background:linear-gradient(90deg,#000004,#1c1044,#4f127b,#812581,#b5367a,#e55964,#fb8761,#fec287,#fcfdbf)}
.legend{font-size:13px;margin:8px 0 4px}.legend .k{display:inline-flex;align-items:center;gap:4px;margin:2px 12px 2px 0}
.ctl{position:sticky;top:0;background:#fffffff0;z-index:5;padding:6px 0;border-bottom:1px solid #e5e5e5;font-size:14px}
.ctl label{margin-right:14px;cursor:pointer}
.row{border-top:1px solid #e3e3e3;padding:12px 0 8px}.badrow{background:#fff8f7}
.strip{display:grid;grid-template-columns:2fr 3fr 3fr 3fr 3fr;gap:10px;align-items:start}.strip>.inp{grid-row:1/3}.strip>.tbl{grid-column:2/6}
.st tr.cfr td{border-top:1px dashed #bbb}.summ tr.cf td{border-top:1px solid #ddd}
.inp figcaption,figure figcaption{font-size:12px;color:#555;text-align:center;margin-top:2px}
.stack{position:relative;cursor:zoom-in}.stack img{width:100%;display:block;border-radius:2px}.stack svg{position:absolute;inset:0;width:100%;height:100%;display:none;pointer-events:none}
.grp{border-top:4px solid #999;padding-top:3px}.gname{font-size:13px;font-weight:600;margin-bottom:3px}
.g3{display:grid;grid-template-columns:repeat(3,1fr);gap:4px}
figure{margin:0}figure img{width:100%;display:block;cursor:zoom-in;border-radius:2px}
.st{margin-top:6px;font-size:13.5px}.st td.chg{color:#444;font-size:12.5px}
.idx{font-size:13.5px}
#lb{display:none;position:fixed;inset:0;background:#000d;z-index:20;align-items:center;justify-content:center;cursor:zoom-out}
#lb>img{max-width:96vw;max-height:90vh}#lb .stack{display:inline-block}#lb .stack img{width:auto;height:auto;max-width:96vw;max-height:90vh}#lb .cap{position:absolute;bottom:8px;left:0;right:0;text-align:center;color:#fff;font-size:14px}
/* overlay switch (CSS only) */
.inp span.ov-d,.inp span.ov-c,.inp span.ov-3,.inp span.ov-0{display:none}
#o-d:checked~main .inp svg.ov-d,#o-c:checked~main .inp svg.ov-c,#o-3:checked~main .inp svg.ov-3{display:block}
#o-d:checked~main .inp span.ov-d,#o-c:checked~main .inp span.ov-c,#o-3:checked~main .inp span.ov-3,#o-0:checked~main .inp span.ov-0{display:inline}
input.sw-r{position:absolute;opacity:0;pointer-events:none}
#o-d:checked~main label[for=o-d],#o-c:checked~main label[for=o-c],#o-3:checked~main label[for=o-3],#o-0:checked~main label[for=o-0]{font-weight:700;text-decoration:underline}
.ov *{vector-effect:non-scaling-stroke}.ov .hs{stroke:#000;stroke-width:3.2}.ov .hx{stroke:#000;stroke-width:4.6}
.ov .is{stroke:#56B4E9;stroke-width:1.2}.ov .ms{stroke:#CC79A7;stroke-width:1.2}.ov .ix{stroke:#56B4E9;stroke-width:2.6}.ov .mx{stroke:#CC79A7;stroke-width:2.6}
.ov .ho{fill:none;stroke:#000;stroke-width:3.2}.ov .io{fill:none;stroke:#56B4E9;stroke-width:1.6}.ov .mo{fill:none;stroke:#CC79A7;stroke-width:1.6}
.ov .if{fill:#56B4E9;stroke:#000;stroke-width:1.2}.ov .mf{fill:#CC79A7;stroke:#000;stroke-width:1.2}
.ov .pr{fill:none;stroke:#000;stroke-width:1.2}.ov .ip{fill:#fff;stroke:#56B4E9;stroke-width:2.4}.ov .mp{fill:#fff;stroke:#CC79A7;stroke-width:2.4}
@media print{.ctl{position:static}#lb{display:none!important}}
"""
    js = """
var lb=document.getElementById('lb'),li=lb.querySelector('#lb>img'),lc=lb.querySelector('section'),lt=lb.querySelector('.cap');
document.addEventListener('click',function(ev){var t=ev.target,sec=t.closest('section.row');
var name=sec?sec.querySelector('h3').firstChild.textContent+' \\u00b7 ':'';
if(t.closest('#lb')){lb.style.display='none';return;}
if(t.closest('.stack')){lc.innerHTML=t.closest('.stack').outerHTML;lc.style.display='block';li.style.display='none';lt.textContent=name+'input with the selected overlay';lb.style.display='flex';}
else if(t.tagName==='IMG'&&t.closest('figure')){li.src=t.src;li.style.display='block';lc.style.display='none';lt.textContent=name+t.closest('.grp').querySelector('.gname').textContent+' \\u00b7 '+t.alt;lb.style.display='flex';}});
document.addEventListener('keydown',function(ev){if(ev.key==='Escape')lb.style.display='none';});
"""
    return f"""<!DOCTYPE html>
<html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Val comparison: configuration 3, d, c and c_fuse_q02</title><style>{css}</style></head>
<body>
<input type=radio name=ov id=o-d class=sw-r checked><input type=radio name=ov id=o-c class=sw-r><input type=radio name=ov id=o-3 class=sw-r><input type=radio name=ov id=o-0 class=sw-r>
<main>
<h1>Val comparison: configuration 3, d (soft step + confidence), c (discrete + confidence) and c_fuse_q02 (c + cue fusion)</h1>
<p class=sub>Understanding Illumination · pipeline study, Stage 6 val solves · the 20 val images (development data since Stage 6; nothing from the test split) ·
taiwei_cui_084 is the known bad-ISD image and sits outside the decision scope.</p>
<h2>Stage 6 summary</h2>
{summary}
<h2>The arms</h2>
{arms}
{diagnosis}
<h2>How to read the rows</h2>
{mapping}
{legend}
<h2>Images</h2>
{index}
<div class=ctl>Overlay on the input:
<label for=o-d>d vs configuration 3</label><label for=o-c>c vs configuration 3</label><label for=o-3>configuration 3's own calls</label><label for=o-0>none</label>
<span class=n>· S per row is per image (pairs of that image only); counts in brackets are eligible pairs.</span></div>
{''.join(rows_html)}
<p class=small style="margin-top:30px">Sources (read-only): pipeline_study/eval/stage6/results.json and rows.json (Stage 6 results entry, commit 87f7ae3),
eval/stage6_diag/results.json (d807f41), eval/strength/results.json (64317e3), eval/cfuse_val/ and eval/cfuse/results.json (471aaf2); solves under pipeline_study/runs/ and
codebase/training/outputs/phase7m/M/batch_cfg3/; weights from the arms' bundles; pair coordinates from annotations-v1.1.
Built by report_assets/val_page_cfuse.py (branch report-assets; val_page.py plus c_fuse_q02); JPEG quality {a.quality}, long side {a.long} px.</p>
<div id=lb><img alt=""><section class=inp></section><div class=cap></div></div>
</main>
<script>{js}</script>
</body></html>
"""


if __name__ == "__main__":
    main()
